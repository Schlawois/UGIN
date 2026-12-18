"""Dynamic loading of models, modules and data within fixed RAM/VRAM budgets.

Only components that are currently needed stay resident. Components are
registered with a loader and (if they carry learning state) a saver. Unloading
never deletes information: a dirty component is persisted atomically first and
only then are its references dropped. Active updates and evaluations pin their
components; pinned components are never unloaded, and a load that cannot fit
next to the pinned set fails with MemoryBudgetError instead of exceeding the
budget. Reloading uses only local, already approved state (no network access).

Budgets are bounded by the existing owner limits: RAM at most 50 % of the
machine, VRAM at most the 85 % allocator fraction used by the trainer. They
cannot be raised from here.
"""

import contextlib
import ctypes
import gc
import json
import os
import threading
import time
import weakref
from pathlib import Path

from .common import atomic_write

MAX_RAM_FRACTION = 0.5
MAX_VRAM_FRACTION = 0.85


class MemoryBudgetError(RuntimeError):
    """Pinned components plus the requested one exceed the fixed budget."""


def resident_bytes():
    """Current process RSS after returning freed heap pages to the OS."""
    gc.collect()
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    pages = int(Path("/proc/self/statm").read_text().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE")


def cuda_allocated():
    import sys

    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return 0
    torch.cuda.synchronize()
    return sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count()))


def tensor_bytes(value, seen=None):
    """Exact bytes held by tensors/arrays reachable through common containers."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return {"cpu": 0, "cuda": 0}
    seen.add(id(value))
    total = {"cpu": 0, "cuda": 0}

    def add(part):
        total["cpu"] += part["cpu"]
        total["cuda"] += part["cuda"]

    import sys

    torch = sys.modules.get("torch")
    if torch is not None:
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            if storage.data_ptr() in seen:
                return total
            seen.add(storage.data_ptr())
            total["cuda" if value.is_cuda else "cpu"] += storage.nbytes()
            return total
        if isinstance(value, torch.nn.Module):
            for tensor in (*value.parameters(), *value.buffers()):
                add(tensor_bytes(tensor, seen))
                if tensor.grad is not None:
                    add(tensor_bytes(tensor.grad, seen))
            return total
        if isinstance(value, torch.optim.Optimizer):
            add(tensor_bytes(value.state, seen))
            return total
    if type(value).__module__.split(".")[0] == "numpy" and hasattr(value, "nbytes"):
        total["cpu"] += int(value.nbytes)
        return total
    if isinstance(value, dict):
        for item in value.values():
            add(tensor_bytes(item, seen))
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            add(tensor_bytes(item, seen))
    elif hasattr(value, "memory_parts"):
        for item in value.memory_parts():
            add(tensor_bytes(item, seen))
    return total


class _Entry:
    def __init__(self, name, loader, saver, estimate, unloader):
        self.name, self.loader, self.saver = name, loader, saver
        self.estimate, self.unloader = estimate, unloader
        self.value = None
        self.pins = 0
        self.dirty = False
        # A modification failed half-way: never save, discard at last unpin.
        self.poisoned = False
        self.used = 0.0
        self.size = {"cpu": 0, "cuda": 0}
        self.loads = self.unloads = self.saves = 0
        self.cold_seconds = []
        # Owned elsewhere and always loaded (see register_resident).
        self.resident_parts = None


class ComponentManager:
    def __init__(
        self,
        ram_budget=None,
        vram_budget=None,
        ram_fraction=0.25,
        journal=None,
        clock=time.monotonic,
    ):
        from .resourceguard import hardware

        if not 0 < ram_fraction <= MAX_RAM_FRACTION:
            raise ValueError("Component RAM budget may not exceed 50 %")
        limit = int(hardware()["ram_bytes"] * MAX_RAM_FRACTION)
        self.ram_budget = int(hardware()["ram_bytes"] * ram_fraction)
        if ram_budget is not None:
            if type(ram_budget) is not int or not 0 < ram_budget <= limit:
                raise ValueError("Component RAM budget may not exceed 50 %")
            self.ram_budget = ram_budget
        self.vram_budget = self._vram_limit()
        if vram_budget is not None:
            if type(vram_budget) is not int or not 0 <= vram_budget <= self.vram_budget:
                raise ValueError("Component VRAM budget exceeds the 85 % fraction")
            self.vram_budget = vram_budget
        self.entries = {}
        self.lock = threading.RLock()
        self.clock = clock
        self.journal = Path(journal) if journal else None
        self.events = []

    @staticmethod
    def _vram_limit():
        import sys

        torch = sys.modules.get("torch")
        if torch is None or not torch.cuda.is_available():
            return 0
        return int(
            min(
                torch.cuda.get_device_properties(i).total_memory
                for i in range(torch.cuda.device_count())
            )
            * MAX_VRAM_FRACTION
        )

    def register(self, name, loader, saver=None, estimate=None, unloader=None):
        """loader() -> object; saver(object) persists learning state atomically."""
        if not isinstance(name, str) or not 1 <= len(name) <= 128:
            raise ValueError("Invalid component name")
        with self.lock:
            if name in self.entries:
                raise ValueError("Component already registered")
            self.entries[name] = _Entry(name, loader, saver, estimate, unloader)

    def register_resident(self, name, parts):
        """A component that another owner keeps loaded (the desktop text
        learner, whose thread holds its model). ``parts()`` returns its arrays.
        It is never unloaded here, but counted in the budget and the status,
        so other components only get the room that is really left."""
        if not isinstance(name, str) or not 1 <= len(name) <= 128:
            raise ValueError("Invalid component name")
        with self.lock:
            if name in self.entries:
                raise ValueError("Component already registered")
            entry = _Entry(name, parts, None, None, None)
            entry.resident_parts, entry.pins, entry.loads = parts, 1, 1
            entry.value = parts()
            entry.size = tensor_bytes(entry.value)
            self.entries[name] = entry
            self._record("resident", entry, bytes=entry.size)

    def _record(self, kind, entry, **extra):
        event = {"event": kind, "component": entry.name, "at": time.time(), **extra}
        self.events.append(event)
        del self.events[:-1000]
        if self.journal:
            with self.journal.open("a") as stream:
                stream.write(json.dumps(event) + "\n")

    def resident(self):
        totals = {"cpu": 0, "cuda": 0}
        for entry in self.entries.values():
            if entry.resident_parts is not None:  # the owner may have grown it
                entry.value = entry.resident_parts()
                entry.size = tensor_bytes(entry.value)
            if entry.value is not None:
                totals["cpu"] += entry.size["cpu"]
                totals["cuda"] += entry.size["cuda"]
        return totals

    def _fits(self, extra, skip=None):
        used = self.resident()
        if skip is not None and skip.value is not None:
            used = {k: used[k] - skip.size[k] for k in used}
        return (
            used["cpu"] + extra["cpu"] <= self.ram_budget
            and used["cuda"] + extra["cuda"] <= self.vram_budget
        )

    def _make_room(self, need, keep):
        """Evict least recently used unpinned components until need fits."""
        while not self._fits(need):
            victims = sorted(
                (
                    e
                    for e in self.entries.values()
                    if e.value is not None and e.pins == 0 and e is not keep
                ),
                key=lambda e: e.used,
            )
            if not victims:
                return False
            self._unload(victims[0], reason="budget")
        return True

    def _load(self, entry):
        estimate = entry.estimate() if callable(entry.estimate) else entry.estimate
        need = dict({"cpu": 0, "cuda": 0}, **(estimate or {}))
        if not self._make_room(need, entry):
            raise MemoryBudgetError(
                f"{entry.name}: pinned components leave no room within the budget"
            )
        started = self.clock()
        value = entry.loader()
        entry.value, entry.dirty = value, False
        entry.size = tensor_bytes(value)
        entry.loads += 1
        entry.cold_seconds.append(self.clock() - started)
        del entry.cold_seconds[:-100]
        if not self._make_room({"cpu": 0, "cuda": 0}, entry):
            # Freshly loaded and clean: dropping it loses nothing.
            self._drop(entry)
            raise MemoryBudgetError(f"{entry.name}: exceeds budget next to pinned set")
        self._record("load", entry, bytes=entry.size, seconds=entry.cold_seconds[-1])

    def _drop(self, entry):
        """Drop the manager's reference; returns whether the object was freed.

        A caller that still holds a reference keeps the memory alive; this is
        reported (False) instead of being claimed as released. None means the
        object type does not support weak references.
        """
        value, entry.value = entry.value, None
        if entry.unloader is not None:
            entry.unloader(value)
        try:
            alive = weakref.ref(value)
        except TypeError:
            alive = None
        del value
        gc.collect()
        import sys

        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
            if self.resident()["cuda"] == 0:
                # cuBLAS keeps per-handle workspaces (64 MiB measured on the
                # GTX 950M) in the caching allocator; they are recreated on the
                # next GPU matrix call, so release them with the last component.
                clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
                if clear is not None:
                    clear()
                # Cached RoPE tables are recomputed on demand; drop the GPU ones too.
                core = sys.modules.get(f"{__package__}.modelcore")
                if core is not None:
                    for key in [k for k in core._ROPE if k[2].type == "cuda"]:
                        del core._ROPE[key]
            torch.cuda.empty_cache()
        return None if alive is None else alive() is None

    def _unload(self, entry, reason):
        if entry.pins:
            raise MemoryBudgetError(f"{entry.name} is pinned by an active operation")
        if entry.value is None:
            return
        if entry.poisoned:
            self._discard(entry)
            return
        if entry.dirty:
            if entry.saver is None:
                raise MemoryBudgetError(f"{entry.name} has unsaved state and no saver")
            # Persist first. If saving fails, the component stays resident and
            # dirty, so no learning state is lost.
            entry.saver(entry.value)
            entry.saves += 1
            entry.dirty = False
        size = entry.size
        released = self._drop(entry)
        entry.unloads += 1
        self._record("unload", entry, bytes=size, reason=reason, released=released)

    @contextlib.contextmanager
    def use(self, name, modify=False):
        """Pin a component for one operation; loads it on demand.

        ``modify=True`` marks it dirty, so it is saved before any later unload.
        The component is unpinned (not unloaded) afterwards.
        """
        with self.lock:
            entry = self.entries[name]
            if entry.value is None:
                self._load(entry)
            entry.pins += 1
            entry.used = self.clock()
        try:
            yield entry.value
        except BaseException:
            with self.lock:
                entry.pins -= 1
                entry.used = self.clock()
                if modify:
                    if entry.saver is None:
                        # No saved state to return to: keep the object as it
                        # is (still unsaved and protected from unloading).
                        entry.dirty = True
                        self._record("error_kept_without_saver", entry)
                    else:
                        # A modification that failed half-way must never be
                        # saved; the next use reloads the last saved state.
                        entry.poisoned = True
                if entry.poisoned and entry.pins == 0:
                    self._discard(entry)
            raise
        else:
            with self.lock:
                entry.pins -= 1
                if modify:
                    entry.dirty = True
                entry.used = self.clock()
                if entry.poisoned and entry.pins == 0:
                    self._discard(entry)
                elif entry.value is not None:
                    entry.size = tensor_bytes(entry.value)

    def _discard(self, entry):
        """Drop a poisoned component without saving; unsaved changes are lost."""
        lost = entry.dirty
        entry.dirty = entry.poisoned = False
        self._drop(entry)
        self._record("discard_after_error", entry, unsaved_lost=lost)

    def unload(self, name):
        with self.lock:
            self._unload(self.entries[name], reason="request")

    def save(self, name):
        with self.lock:
            entry = self.entries[name]
            if entry.poisoned:
                raise MemoryBudgetError(f"{name} failed mid-update; refusing to save")
            if entry.value is not None and entry.dirty and entry.saver:
                entry.saver(entry.value)
                entry.saves += 1
                entry.dirty = False

    def release_idle(self, seconds):
        """Unload unpinned components unused for at least ``seconds``."""
        with self.lock:
            now = self.clock()
            for entry in self.entries.values():
                if entry.value is not None and not entry.pins and now - entry.used >= seconds:
                    self._unload(entry, reason="idle")

    def unload_all(self):
        with self.lock:
            for entry in self.entries.values():
                if entry.pins == 0:
                    self._unload(entry, reason="shutdown")

    def status(self):
        with self.lock:
            return {
                "ram_budget": self.ram_budget,
                "vram_budget": self.vram_budget,
                "resident": self.resident(),
                "components": {
                    e.name: {
                        "loaded": e.value is not None,
                        "pinned": e.pins,
                        "dirty": e.dirty,
                        "bytes": e.size if e.value is not None else {"cpu": 0, "cuda": 0},
                        "loads": e.loads,
                        "unloads": e.unloads,
                        "saves": e.saves,
                        "cold_seconds_last": e.cold_seconds[-1] if e.cold_seconds else None,
                    }
                    for e in self.entries.values()
                },
            }


class TrainingSession:
    """A trainable model whose full learning state can leave and re-enter memory.

    Persisted with modeltrain.save_checkpoint (weights, AdamW state, sampler
    RNG, torch RNG, step, data/settings binding, lineage). The session keeps
    its own torch RNG so interleaving several sessions in one process still
    gives exactly the same updates as running each alone.
    """

    def __init__(
        self,
        model,
        optimizer,
        generator,
        step,
        data,
        settings,
        torch_rng,
        data_sha=None,
        cuda_rng=None,
    ):
        self.model, self.optimizer, self.generator = model, optimizer, generator
        self.step_count, self.data, self.settings = step, data, settings
        self.torch_rng, self.data_sha, self.cuda_rng = torch_rng, data_sha, cuda_rng
        self.dataset = None
        self.thermal = None
        self.thermal_wait_seconds = 0.0
        # Optional owner stop (a callable returning true) that also ends a
        # thermal wait; the wait itself has no time limit (decision 14).
        self.stop = None

    @staticmethod
    def _cuda_devices(device):
        import torch

        device = torch.device(device)
        if device.type != "cuda":
            return []
        return [device.index if device.index is not None else torch.cuda.current_device()]

    @contextlib.contextmanager
    def _own_rng(self):
        """Run with this session's CPU (and CUDA) RNG; keep the advanced state."""
        import torch

        cuda = self._cuda_devices(self.model.embedding.weight.device)
        with torch.random.fork_rng(devices=cuda):
            torch.set_rng_state(self.torch_rng)
            if cuda and self.cuda_rng is not None:
                torch.cuda.set_rng_state(self.cuda_rng, cuda[0])
            yield
            self.torch_rng = torch.get_rng_state()
            if cuda:
                self.cuda_rng = torch.cuda.get_rng_state(cuda[0])

    def memory_parts(self):
        return (self.model, self.optimizer)

    @classmethod
    def create(cls, config, data, settings, device="cpu"):
        import torch

        from .lineage import attach, extend, model_payload
        from .modeldata import file_digest
        from .modeltypes import build_model, configuration

        cuda = cls._cuda_devices(device)
        with torch.random.fork_rng(devices=cuda):
            torch.manual_seed(settings["seed"])
            model = build_model(configuration(config)).to(device)
            torch_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state(cuda[0]) if cuda else None
        model.training_history, model.history_complete = [], True
        attach(model, extend(model_payload(model), data), True)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=settings["lr"], weight_decay=0.01
        )
        generator = torch.Generator().manual_seed(settings["seed"])
        session = cls(
            model,
            optimizer,
            generator,
            0,
            str(data),
            dict(settings),
            torch_rng,
            cuda_rng=cuda_rng,
        )
        session.data_sha = file_digest(data)
        return session

    @classmethod
    def load(cls, folder, device="cpu"):
        import torch

        from .modeldata import file_digest
        from .modeltrain import load_checkpoint

        folder = Path(folder)
        pointer = json.loads((folder / "latest.json").read_text())
        path = folder / pointer["checkpoint"]
        if file_digest(path) != pointer["sha256"]:
            raise ValueError("Session checkpoint changed")
        model, state = load_checkpoint(path, device)
        if state["optimizer"] is None or file_digest(pointer["data"]) != state["data_sha256"]:
            raise ValueError("Session resume requires optimizer and unchanged data")
        settings = state["settings"]
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=settings["lr"], weight_decay=0.01
        )
        optimizer.load_state_dict(state["optimizer"])
        generator = torch.Generator()
        generator.set_state(state["sampler_rng"])
        session = cls(
            model,
            optimizer,
            generator,
            state["step"],
            pointer["data"],
            settings,
            state["torch_rng"],
        )
        cuda = cls._cuda_devices(device)
        if cuda and state.get("cuda_rng"):
            session.cuda_rng = state["cuda_rng"][cuda[0]]
        session.data_sha = state["data_sha256"]
        return session

    def save(self, folder):
        """Immutable step checkpoint plus atomic pointer; old checkpoints stay."""
        from .modeldata import file_digest
        from .modeltrain import save_checkpoint

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if file_digest(self.data) != self.data_sha:
            raise ValueError("Dataset changed; refusing session checkpoint")
        name = f"step-{self.step_count:09d}.pt"
        path = folder / name
        if not path.exists():
            # save_checkpoint records the current global RNGs, i.e. this
            # session's own CPU/CUDA state inside _own_rng.
            with self._own_rng():
                save_checkpoint(
                    path,
                    self.model,
                    self.optimizer,
                    self.step_count,
                    self.data_sha,
                    self.settings,
                    self.generator,
                )
        atomic_write(
            folder / "latest.json",
            json.dumps(
                {"checkpoint": name, "sha256": file_digest(path), "data": self.data}
            ).encode(),
        )
        return path

    def close(self):
        if self.dataset is not None:
            self.dataset.close()
            self.dataset = None

    def train_steps(self, count):
        """Exactly the modeltrain update rule (AdamW, warmup, clipping, area
        weights)."""
        import torch

        from .modeldata import Dataset
        from .modeltrain import accumulate_gradients, area_weights

        if self.dataset is None:
            self.dataset = Dataset(self.data, "train", self.model.config.context)
            self.weight_of = area_weights(self.dataset)
        device = self.model.embedding.weight.device
        losses = []
        if self.thermal is None:
            from .resourceguard import ThermalGuard

            self.thermal = ThermalGuard(gpu=device.type == "cuda")
        with self._own_rng():
            for _ in range(count):
                # Same 90/75 degC rule as the out-of-process trainers.
                self.thermal_wait_seconds += self.thermal.hold(stop=self.stop)
                self.step_count += 1
                b, a = self.settings["batch"], self.settings["accumulate"]
                self.model.train()
                self.optimizer.zero_grad(set_to_none=True)
                indices = torch.randint(
                    len(self.dataset), (b * a,), generator=self.generator
                ).tolist()
                tokens = sum(
                    sum(t != -100 for t in self.dataset[i][1]) for i in indices
                )
                total = accumulate_gradients(
                    self.model, self.dataset, indices, b, self.weight_of, device
                )
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 1.0, error_if_nonfinite=True
                )
                lr = self.settings["lr"] * min(
                    1.0, self.step_count / max(1, self.settings["warmup"])
                )
                for group in self.optimizer.param_groups:
                    group["lr"] = lr
                self.optimizer.step()
                losses.append(total / tokens)
        return losses


def register_session(manager, name, folder, config, data, settings, device="cpu"):
    """Register a trainable session that is created once and later reloaded."""
    folder = Path(folder)

    def loader():
        if (folder / "latest.json").exists():
            return TrainingSession.load(folder, device)
        session = TrainingSession.create(config, data, settings, device)
        session.save(folder)
        return session

    manager.register(
        name,
        loader,
        saver=lambda session: session.save(folder),
        estimate=lambda: _estimate(config, device),
        unloader=lambda session: session.close(),
    )


def _estimate(config, device="cpu"):
    from .modelconfig import configuration

    # Weights plus two AdamW moments plus gradients, float32, on the device.
    size = 16 * configuration(config).parameters()
    if str(device).startswith("cuda"):
        return {"cpu": 0, "cuda": size}
    return {"cpu": size, "cuda": 0}


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["demo"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    from .memorydemo import run

    print(json.dumps(run(Path(args.output), args.cycles, device=args.device), indent=2))


if __name__ == "__main__":
    main()

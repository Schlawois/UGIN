"""Owner-side bridge from cycle training to USD and quarantined worker results.

Remote mode uses private USD staging and authenticated result retrieval. The
legacy owner-coordinator mode keeps its direct read-only queue access.
"""

import json
import re
import shutil
import sqlite3
from pathlib import Path

from .common import atomic_write, canonical, rpc
from .dispatch_round import advance, prepare
from .modeldata import file_digest
from .trainsettings import DEFAULTS, checkpoint_settings, validate


class DistributedTraining:
    def __init__(
        self, config_root, queue_home, worker, socket, transport=rpc, *, remote=False
    ):
        self.config = str(Path(config_root).resolve())
        self.home = Path(queue_home).resolve()
        self.worker, self.socket, self.transport = worker, socket, transport
        self.remote = remote

    def __call__(self, args, attempt, stop):
        if stop.exists():
            raise InterruptedError("Owner STOP marker detected")
        options = dict(zip(args[2::2], args[3::2], strict=True))
        optional = {
            "lr": float,
            "focus_domain": str,
            "seed": int,
            "warmup": int,
            "precision": str,
        }
        settings = None
        if any("--" + name.replace("_", "-") in options for name in optional):
            settings = validate(
                {
                    name: cast(options["--" + name.replace("_", "-")])
                    if "--" + name.replace("_", "-") in options
                    else DEFAULTS[name]
                    for name, cast in optional.items()
                }
            )
        batch = int(options.get("--batch", 2))
        accumulate = int(options.get("--accumulate", 1))
        expected = checkpoint_settings(settings, batch, accumulate)
        folder = attempt / "dispatch"
        binding = {
            "config": self.config,
            "queue": str(self.home),
            "worker": self.worker,
            "socket": self.socket,
            "data": file_digest(options["--data"]),
            "model_config": file_digest(options["--config"]),
            "steps": int(options["--steps"]),
            "initializer": file_digest(options["--initialize-bundle"])
            if "--initialize-bundle" in options
            else None,
        }
        if self.remote:
            binding["private_usd_transport"] = True
        if settings is not None or batch != 2 or accumulate != 1:
            binding["expected_settings"] = expected
        binding_path = attempt / "dispatch-binding.json"
        if binding_path.exists():
            if json.loads(binding_path.read_text()) != binding:
                raise ValueError("Pending dispatch settings changed")
        else:
            atomic_write(binding_path, canonical(binding))
        if not folder.exists():
            if "--initialize" in options:
                raise ValueError(
                    "Distributed continuation requires an assessed tensor bundle"
                )
            initializer = options.get("--initialize-bundle")
            if self.remote:
                from .dispatch_client import prepare as remote_prepare

                remote_prepare(
                    folder,
                    options["--data"],
                    options["--config"],
                    self.worker,
                    binding["steps"],
                    initializer,
                    batch=batch,
                    accumulate=accumulate,
                    training_settings=settings,
                )
            else:
                prepare(
                    folder,
                    self.config,
                    options["--data"],
                    options["--config"],
                    self.worker,
                    binding["steps"],
                    initializer,
                    batch=batch,
                    accumulate=accumulate,
                    training_settings=settings,
                )
        if self.remote:
            from .dispatch_client import advance as stage_advance
            from .dispatch_client import receive

            state = json.loads((folder / "state.json").read_text())
            if state["status"] == "staging":
                stage_advance(folder, self.socket, self.transport)
                return False
        state = advance(folder, self.socket, self.transport)
        if state["status"] in ("rejected", "needs_inspection"):
            raise RuntimeError("Distributed round stopped: " + state["status"])
        if state["status"] != "quarantined":
            return False
        job = state["dispatch"]["job"]
        if not re.fullmatch(r"[0-9a-f]{32}", job):
            raise ValueError("Invalid approved job identifier")
        if self.remote:
            destination = Path(options["--output"]) / f"step-{binding['steps']:09d}.pt"
            destination.parent.mkdir(exist_ok=True)
            return receive(
                folder,
                self.socket,
                state["request"],
                destination,
                self.transport,
                expected_job=job,
                expected_manifest=state["params"]["manifest"],
            )
        network = self.home / "network"
        # Read-only owner access; do not create another queue if the path is wrong.
        with sqlite3.connect(
            (network / "queue.sqlite").as_uri() + "?mode=ro", uri=True
        ) as db:
            row = db.execute(
                "SELECT state,spec,result FROM jobs WHERE id=?", (job,)
            ).fetchone()
        if not row or row[0] != "completed":
            raise ValueError("Approved result is not completed")
        spec = json.loads(row[1])
        manifest = state["params"]["manifest"]
        for name in (
            "data_sha256",
            "config",
            "steps",
            "batch",
            "accumulate",
            "initialize_sha256",
        ):
            if spec[name] != manifest[name]:
                raise ValueError("Result job differs from approved inputs")
        if spec.get("training_settings") != manifest.get("training_settings"):
            raise ValueError("Result job differs from approved training settings")
        if spec["allowed_worker"] != self.worker:
            raise ValueError("Result recipient mismatch")
        match = re.fullmatch(re.escape(job) + r"-([0-9a-f]{64})\.pt", row[2] or "")
        if not match:
            raise ValueError("Invalid quarantine filename")
        source = network / "results" / row[2]
        if source.is_symlink() or not 0 < source.stat().st_size <= 2 * 1024**3:
            raise ValueError("Invalid quarantine file")
        destination = Path(options["--output"]) / f"step-{binding['steps']:09d}.pt"
        destination.parent.mkdir(exist_ok=True)
        if destination.exists():
            if file_digest(destination) != match[1]:
                raise ValueError("Existing returned checkpoint changed")
        else:
            temporary = destination.with_suffix(".incoming")
            if temporary.exists():
                raise ValueError("Interrupted incoming copy requires owner inspection")
            try:
                with source.open("rb") as src, temporary.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                if file_digest(temporary) != match[1]:
                    raise ValueError("Worker result checksum mismatch")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        # This only supplies candidate bytes. The cycle must independently assess.
        return True

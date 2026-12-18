"""Measured acceptance run for the dynamic component manager.

Two model/data configurations alternate under a RAM budget that holds only one
of them, so every switch really unloads the other. Reported numbers are
measured in this process (RSS from /proc, exact tensor bytes), not simulated.
"""

import json
import time
from pathlib import Path

from .memorymanager import (
    ComponentManager,
    cuda_allocated,
    register_session,
    resident_bytes,
)
from .modelconfig import configuration

TRANSFORMER = {
    "width": 256,
    "layers": 4,
    "heads": 4,
    "context": 128,
    "expansion": 3,
    "checkpoint_blocks": False,
}
GRAPH = {
    "kind": "graph",
    "context": 128,
    "spec": {
        "schema": 1,
        "context": 128,
        "embedding": 128,
        "nodes": [
            {"id": "a", "op": "gru", "inputs": ["input"], "width": 192},
            {"id": "b", "op": "gru", "inputs": ["a"], "width": 192},
            {"id": "n", "op": "rmsnorm", "inputs": ["b"]},
        ],
        "output": "n",
    },
}
SETTINGS = {"batch": 2, "accumulate": 1, "lr": 0.002, "warmup": 2, "seed": 41,
            "precision": "float32"}


def datasets(root):
    from .modeldata import prepare

    rows = {
        "math": [
            dict(domain="Mathematik", question=f"{a}+{b}?", answer=str(a + b),
                 family=f"add-{a}-{b}", provenance="synthetic exact", license="local")
            for a in range(12) for b in range(12)
        ],
        "logic": [
            dict(domain="Logik", question=f"{a}<{b} und {b}<{c}?",
                 answer="wahr" if a < b < c else "falsch",
                 family=f"chain-{a}-{b}-{c}", provenance="synthetic exact",
                 license="local")
            for a in range(6) for b in range(6) for c in range(6)
        ],
    }
    paths = {}
    for name, items in rows.items():
        source = root / f"{name}.jsonl"
        source.write_text("".join(json.dumps(r) + "\n" for r in items))
        paths[name] = root / f"{name}.sqlite"
        if not paths[name].exists():
            prepare(source, paths[name], 128)
    return paths


def probe(session):
    """Deterministic forward pass and validation loss on fixed inputs."""
    import torch

    from .modeldata import Dataset
    from .modeltrain import evaluate

    session.model.eval()
    with torch.no_grad():
        x = torch.arange(1, 33, dtype=torch.long)[None, :] % 250
        logits = session.model(x.to(session.model.embedding.weight.device))
    validation = Dataset(session.data, "validation", session.model.config.context)
    try:
        nll = evaluate(session.model, validation, limit=16)["nll"]
    finally:
        validation.close()
    return logits.detach().cpu().clone(), nll


def identical(first, second):
    import torch

    a, b = first.model.state_dict(), second.model.state_dict()
    if a.keys() != b.keys() or not all(torch.equal(a[k], b[k]) for k in a):
        return False
    oa, ob = first.optimizer.state_dict()["state"], second.optimizer.state_dict()["state"]
    return oa.keys() == ob.keys() and all(
        torch.equal(oa[k][f], ob[k][f]) for k in oa for f in ("exp_avg", "exp_avg_sq")
    ) and first.step_count == second.step_count and torch.equal(
        first.generator.get_state(), second.generator.get_state()
    )


def run(output, cycles=3, steps=4, device="cpu"):
    import os

    cuda = str(device).startswith("cuda")
    if cuda:
        # Deterministic cuBLAS/cuDNN kernels so the bitwise comparison with the
        # uninterrupted reference is meaningful on the GPU as well.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    from .memorymanager import TrainingSession

    torch.set_num_threads(1)
    if cuda:
        torch.use_deterministic_algorithms(True)
    kind = "cuda" if cuda else "cpu"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = datasets(output)
    configs = {"transformer-math": (TRANSFORMER, data["math"]),
               "graph-logic": (GRAPH, data["logic"])}
    # Budget fits the larger session alone but not both together.
    sizes = sorted(16 * configuration(c).parameters() for c, _ in configs.values())
    budget = sizes[-1] + sizes[0] // 2
    limits = {"vram_budget": budget} if cuda else {"ram_budget": budget}
    manager = ComponentManager(journal=output / "journal.jsonl", **limits)
    for name, (config, path) in configs.items():
        register_session(
            manager, name, output / "sessions" / name, config, path, SETTINGS, device
        )
    baseline = resident_bytes()
    switches, last = [], {}
    for cycle in range(cycles):
        for name in configs:
            started = time.monotonic()
            with manager.use(name, modify=True) as session:
                losses = session.train_steps(steps)
                last[name] = probe(session)
            del session  # callers must not keep references across unloads
            rss = resident_bytes()
            status = manager.status()
            switches.append({
                "cycle": cycle, "component": name, "seconds": time.monotonic() - started,
                "train_nll": losses, "validation_nll": last[name][1],
                "loaded": [k for k, v in status["components"].items() if v["loaded"]],
                "managed_bytes": status["resident"][kind], "rss_bytes": rss,
                "cuda_allocated_bytes": cuda_allocated(),
                "cuda_reserved_bytes": torch.cuda.memory_reserved() if cuda else 0,
            })
    loaded_rss = resident_bytes()
    loaded_bytes = manager.status()["resident"][kind]
    loaded_cuda = cuda_allocated()
    manager.unload_all()
    unloaded_rss = resident_bytes()
    unloaded_cuda = cuda_allocated()
    reload = {}
    for name in configs:
        with manager.use(name) as session:
            logits, nll = probe(session)
        del session
        reload[name] = {"logits_identical": bool(torch.equal(logits, last[name][0])),
                        "validation_nll_identical": nll == last[name][1]}
        manager.unload(name)
    # Uninterrupted reference: same configuration, never unloaded.
    continuation = {}
    for name, (config, path) in configs.items():
        reference = TrainingSession.create(config, path, SETTINGS, device)
        for _ in range(cycles):
            reference.train_steps(steps)
        with manager.use(name) as resumed:
            continuation[name] = identical(reference, resumed)
        del resumed
        reference.close()
        del reference
    manager.unload_all()
    status = manager.status()
    report = {
        "budget_bytes": budget,
        "budget_kind": "vram" if cuda else "ram",
        "cuda_allocated_with_component_loaded_bytes": loaded_cuda,
        "cuda_allocated_after_unload_all_bytes": unloaded_cuda,
        "baseline_rss_bytes": baseline,
        "rss_with_component_loaded_bytes": loaded_rss,
        "managed_bytes_loaded": loaded_bytes,
        "rss_after_unload_bytes": unloaded_rss,
        "rss_released_bytes": loaded_rss - unloaded_rss,
        "switches": switches,
        "reload": reload,
        "identical_continuation_vs_uninterrupted": continuation,
        "loads": {k: v["loads"] for k, v in status["components"].items()},
        "unloads": {k: v["unloads"] for k, v in status["components"].items()},
        "saves": {k: v["saves"] for k, v in status["components"].items()},
        "cold_load_seconds": [e["seconds"] for e in manager.events if e["event"] == "load"],
        "unloads_released": [
            e["released"] for e in manager.events if e["event"] == "unload"
        ],
        "never_both_resident": all(len(s["loaded"]) == 1 for s in switches),
        # RSS change when the previous component is evicted for the next one.
        "rss_transitions": [
            {
                "from": a["component"],
                "to": b["component"],
                "managed_delta_bytes": b["managed_bytes"] - a["managed_bytes"],
                "rss_delta_bytes": b["rss_bytes"] - a["rss_bytes"],
                "cuda_allocated_delta_bytes": b["cuda_allocated_bytes"]
                - a["cuda_allocated_bytes"],
            }
            for a, b in zip(switches, switches[1:])
        ],
        "device": str(device),
        "deterministic_algorithms": bool(cuda),
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "torch": str(torch.__version__),
        "cuda_allocated_after_unload": cuda_allocated(),
        "vram": "measured" if cuda else "not measured: run with --device cuda",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

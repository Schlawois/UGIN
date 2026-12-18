"""Bounded owner-started learning cycles; never activates or grants permissions."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from .common import atomic_write, canonical
from .modeldata import file_digest, prepare
from .modelworld import generate
from .resourceguard import (
    MEMORY_EXIT_CODE,
    ResourceDeferred,
    ThermalGuard,
    process_tree_usage,
)


def _signal_all(pids, signum):
    for pid in pids:
        try:
            os.kill(pid, signum)
        except ProcessLookupError:
            pass


def _die_with_parent():
    """Stage processes must not outlive (or stay frozen after) the runner."""
    if sys.platform == "linux":
        import ctypes

        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0)


def _tree(pid):
    try:
        return set(process_tree_usage(pid)["pids"])
    except (FileNotFoundError, ProcessLookupError):
        return set()


def command(args, log, stop, seconds):
    """Fixed module commands with a wall-clock deadline and owner stop marker."""
    if stop.exists():
        raise InterruptedError("Owner STOP marker detected")
    with Path(log).open("wb") as stream:
        child = subprocess.Popen(
            [sys.executable, "-m", *args],
            stdout=stream,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            preexec_fn=_die_with_parent,
        )
        frozen: set[int] = set()
        try:
            deadline = time.monotonic() + seconds
            thermal = ThermalGuard()
            while child.poll() is None:
                if stop.exists():
                    raise InterruptedError("Owner STOP marker detected")
                if time.monotonic() >= deadline:
                    if thermal.pauses:
                        # The budget kept running while the stage was frozen.
                        raise InterruptedError(
                            "Cycle stage budget ended after a thermal pause"
                        )
                    raise TimeoutError("Cycle stage exceeded owner time budget")
                hot, changed = thermal.update(time.monotonic())
                if hot:
                    # Freeze the whole tree: sandboxed workers may run in their
                    # own session and are not reached by the group signal.
                    if changed:
                        os.killpg(child.pid, signal.SIGSTOP)
                    new = _tree(child.pid) - frozen
                    _signal_all(new, signal.SIGSTOP)
                    frozen |= new
                elif changed:
                    _signal_all(frozen, signal.SIGCONT)
                    os.killpg(child.pid, signal.SIGCONT)
                    frozen.clear()
                time.sleep(0.1)
            if child.returncode == MEMORY_EXIT_CODE:
                # Decision 14: the trainer's allocator ran out; no failure.
                raise ResourceDeferred(
                    "memory_alloc", f"Stage paused by the RAM limit; inspect {log}"
                )
            if child.returncode:
                if thermal.pauses:
                    raise InterruptedError(
                        f"Stage exited with {child.returncode} after a thermal "
                        f"pause; inspect {log}"
                    )
                raise RuntimeError(f"Stage failed; inspect {log}")
        finally:
            _signal_all(frozen, signal.SIGCONT)
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGCONT)
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()


def create(
    root,
    config,
    source,
    audit,
    baseline,
    rounds=3,
    steps=100,
    count=60,
    maze_size=3,
    switch_size=4,
    seconds=600,
    adaptive_goals=False,
):
    limits = (
        (rounds, 1, 16),
        (steps, 1, 100000),
        (count, 30, 1000),
        (maze_size, 3, 12),
        (switch_size, 3, 8),
        (seconds, 10, 86400),
    )
    if any(type(v) is not int or not low <= v <= high for v, low, high in limits):
        raise ValueError("Invalid owner cycle limits")
    from .modeltypes import configuration

    cfg = configuration(json.loads(Path(config).read_text()))
    cfg.validate()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    inputs = {
        "config.json": config,
        "source.jsonl": source,
        "audit.sqlite": audit,
        "baseline.npz": baseline,
    }
    for name, path in inputs.items():
        shutil.copyfile(path, root / name)
    plan = {
        "schema": 1,
        "rounds": rounds,
        "steps": steps,
        "count": count,
        "maze_size": maze_size,
        "switch_size": switch_size,
        "seconds": seconds,
        "adaptive_goals": bool(adaptive_goals),
        "inputs": {name: file_digest(root / name) for name in inputs},
    }
    atomic_write(root / "plan.json", canonical(plan))
    atomic_write(
        root / "state.json", canonical({"schema": 1, "rounds": [], "status": "ready"})
    )
    return plan


def run(root, registry, runner=command, distributed=None):
    if os.name != "posix":
        raise RuntimeError("Cycle process supervision currently requires Linux/POSIX")
    root, registry = Path(root).resolve(), Path(registry).resolve()
    lock = root / "cycle.lock"
    lock.mkdir()  # A stale lock after a machine crash requires owner inspection.
    try:
        plan = json.loads((root / "plan.json").read_text())
        state = json.loads((root / "state.json").read_text())
        if state.get("dispatch_required") and distributed is None:
            raise ValueError("This cycle requires its configured USD dispatch bridge")
        for name, digest in plan["inputs"].items():
            if file_digest(root / name) != digest:
                raise ValueError("Cycle input changed; create a new experiment")
        for record in state["rounds"]:
            for name in ("checkpoint", "data"):
                path = (root / record[name]).resolve()
                if (
                    not path.is_relative_to(root)
                    or file_digest(path) != record[name + "_sha256"]
                ):
                    raise ValueError("Completed cycle artifact changed")
            evidence_records = list(record.get("world_reports", {}).values())
            if "assessment_sha256" in record:
                evidence_records.append(
                    {
                        "path": record["assessment"],
                        "sha256": record["assessment_sha256"],
                    }
                )
            for item in evidence_records:
                path = (root / item["path"]).resolve()
                if not path.is_relative_to(root) or file_digest(path) != item["sha256"]:
                    raise ValueError("Completed cycle evidence changed")
        from .learning_memory import record_round

        for completed in state["rounds"]:
            record_round(root, completed)
        if state["status"] == "awaiting_owner":
            return state
        from .modeldata import Dataset
        from .modeltypes import configuration

        expected_config = asdict(
            configuration(json.loads((root / "config.json").read_text()))
        )
        context = expected_config["context"]
        audit = Dataset(root / "audit.sqlite", "validation", context)
        try:
            excluded = {
                r[0] for r in audit.db.execute("SELECT DISTINCT family FROM samples")
            }
        finally:
            audit.close()
        for index in range(len(state["rounds"]), plan["rounds"]):
            if (root / "STOP").exists():
                raise InterruptedError("Owner STOP marker detected")
            resuming = (
                distributed is not None and state.get("status") == "awaiting_dispatch"
            )
            if resuming:
                attempt = (root / state["current"]).resolve()
                if attempt.parent != root:
                    raise ValueError("Round path escaped laboratory")
                prepared = state["prepared"]
                sizes, chosen = prepared["sizes"], prepared["chosen"]
                data = attempt / "training.sqlite"
                if file_digest(data) != prepared["data_sha256"]:
                    raise ValueError("Pending training data changed")
            else:
                attempt = root / f"round-{index + 1:03d}-{uuid.uuid4().hex[:8]}"
                attempt.mkdir()
                state.pop("error", None)
                state.update(status="running", current=attempt.name)
                atomic_write(root / "state.json", canonical(state))
                sizes = {kind: plan[f"{kind}_size"] for kind in ("maze", "switch")}
                chosen = None
                if plan.get("adaptive_goals"):
                    from .research_goals import GoalPolicy

                    goals = [
                        f"{kind}:{size}"
                        for kind, maximum in (("maze", 12), ("switch", 8))
                        for size in range(
                            sizes[kind], min(maximum, sizes[kind] + 2) + 1
                        )
                    ]
                    policy = GoalPolicy(goals)
                    for prior in state["rounds"]:
                        if prior.get("goal") in policy.history:
                            outcome = prior["goal_outcome"]
                            policy.observe(
                                prior["goal"], outcome["solved"], outcome["examples"]
                            )
                    chosen = policy.choose()
                    kind, size = chosen.split(":")
                    sizes[kind] = int(size)
                for kind in ("maze", "switch"):
                    generate(
                        attempt / f"{kind}.jsonl",
                        kind,
                        sizes[kind],
                        plan["count"],
                        seed=1000000 * index + 100,
                    )
                # Rehearse the owner's base corpus each round; audit rows never enter training.
                rows, seen = [], set()
                for source in (
                    root / "source.jsonl",
                    attempt / "maze.jsonl",
                    attempt / "switch.jsonl",
                ):
                    for line in source.read_text().splitlines():
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        if row["family"] in excluded:
                            raise ValueError(
                                "Training family overlaps the independent audit corpus"
                            )
                        key = (row["question"] or row["answer"]).casefold().strip()
                        if key in seen:
                            raise ValueError("Duplicate task in cycle corpus")
                        seen.add(key)
                        rows.append(row)
                combined = attempt / "training.jsonl"
                combined.write_text(
                    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
                )
                data = attempt / "training.sqlite"
                prepare(combined, data, context)
                state["prepared"] = {
                    "sizes": sizes,
                    "chosen": chosen,
                    "data_sha256": file_digest(data),
                }
                atomic_write(root / "state.json", canonical(state))
            args = [
                "ugin.modeltrain",
                "train",
                "--config",
                str(root / "config.json"),
                "--data",
                str(data),
                "--output",
                str(attempt / "run"),
                "--steps",
                str(plan["steps"]),
                "--batch",
                "2",
                "--accumulate",
                "1",
            ]
            initializer = None
            initializer_sha = None
            legacy_sources_needed = False
            if state["rounds"]:
                from .modeldeploy import Registry

                review = state["rounds"][-1]["review"]
                if (
                    not isinstance(review, str)
                    or len(review) != 32
                    or any(c not in "0123456789abcdef" for c in review)
                ):
                    raise ValueError("Invalid completed review identifier")
                initializer = Registry(registry).root / "reviews" / review / "model.npz"
                assessment = json.loads(
                    (root / state["rounds"][-1]["assessment"]).read_text()
                )
                initializer_sha = assessment["bundle_sha256"]
                if (
                    initializer.is_symlink()
                    or file_digest(initializer) != initializer_sha
                ):
                    raise ValueError("Assessed initializer bundle changed")
                legacy_sources_needed = not assessment.get("lineage", {}).get(
                    "families_complete", False
                )
                args += ["--initialize-bundle", str(initializer)]
            from .trainsettings import checkpoint_settings

            expected_settings = checkpoint_settings(batch=2, accumulate=1)
            settings_path = attempt / "training-settings.json"
            if settings_path.exists() and settings_path.read_bytes() != canonical(
                expected_settings
            ):
                raise ValueError("Prepared cycle training settings changed")
            atomic_write(settings_path, canonical(expected_settings))
            if distributed is not None:
                # Persist before the handoff so crashes cannot silently start a new job.
                state["dispatch_required"] = True
                state["status"] = "awaiting_dispatch"
                atomic_write(root / "state.json", canonical(state))
                if not distributed(args, attempt, root / "STOP"):
                    return state
                state["status"] = "running"
            else:
                runner(args, attempt / "training.log", root / "STOP", plan["seconds"])
            checkpoint = attempt / "run" / f"step-{plan['steps']:09d}.pt"
            if not checkpoint.is_file():
                raise RuntimeError("Training returned without a checkpoint")
            data_paths = [str(root / r["data"]) for r in state["rounds"]] + [str(data)]
            # Assessment is separate from training and never calls Registry.activate.
            from .modeldeploy import Registry

            active = Registry(registry).active()
            args = [
                "ugin.modeldeploy",
                "--registry",
                str(registry),
                "assess",
                "--candidate",
                str(checkpoint),
                "--training-data",
                str(data),
                "--audit-data",
                str(root / "audit.sqlite"),
                "--seconds",
                str(min(plan["seconds"], 3600)),
                "--expected-config",
                str(root / "config.json"),
                "--expected-steps",
                str(plan["steps"]),
                "--expected-settings",
                str(settings_path),
            ]
            if not active:
                args += ["--baseline", str(root / "baseline.npz")]
            if initializer is not None:
                if file_digest(initializer) != initializer_sha:
                    raise ValueError(
                        "Assessed initializer bundle changed during training"
                    )
                args += ["--initializer-bundle", str(initializer)]
            if legacy_sources_needed:
                for path in data_paths[:-1]:
                    args += ["--prior-training-data", path]
            log = attempt / "assessment.json"
            runner(args, log, root / "STOP", plan["seconds"] + 15)
            report = json.loads(log.read_text())
            if (
                report["config"] != expected_config
                or type(report["steps"]) is not int
                or report["steps"] != plan["steps"]
            ):
                raise ValueError(
                    "Candidate differs from approved architecture or steps"
                )
            from .trainsettings import validate_checkpoint_settings

            if (
                validate_checkpoint_settings(report.get("settings"))
                != expected_settings
                or report.get("initializer_sha256") != initializer_sha
            ):
                raise ValueError(
                    "Independent review differs from cycle training inputs"
                )
            # A distributed retry keeps its approved job. Its previous evaluation
            # may be partial, so always write a new set of evidence files.
            evaluation = attempt / ("evaluation-" + uuid.uuid4().hex)
            evaluation.mkdir()
            world_reports = {}
            for kind in ("maze", "switch"):
                world_report = evaluation / f"{kind}-failures.json"
                args = [
                    "ugin.modelworld",
                    "evaluate",
                    "--checkpoint",
                    str(checkpoint),
                    "--kind",
                    kind,
                    "--size",
                    str(sizes[kind]),
                    "--count",
                    "6",
                    "--seed",
                    str(900000 + index * 1000000),
                    "--output",
                    str(world_report),
                ]
                for path in data_paths:
                    args += ["--training-data", path]
                runner(
                    args,
                    attempt / f"{kind}-evaluation.log",
                    root / "STOP",
                    plan["seconds"],
                )
                world_reports[kind] = {
                    "path": str(world_report.relative_to(root)),
                    "sha256": file_digest(world_report),
                }
            for kind, evidence in world_reports.items():
                # Compatibility copies for owners; records bind the unique files.
                atomic_write(
                    attempt / f"{kind}-failures.json",
                    (root / evidence["path"]).read_bytes(),
                )
            record = {
                "checkpoint": str(checkpoint.relative_to(root)),
                "checkpoint_sha256": file_digest(checkpoint),
                "data": str(data.relative_to(root)),
                "data_sha256": file_digest(data),
                "review": report["review"],
                "passed": report["passed"],
                "assessment": str(log.relative_to(root)),
                "assessment_sha256": file_digest(log),
                "world_reports": world_reports,
            }
            if chosen:
                outcome = json.loads(
                    (root / world_reports[chosen.split(":")[0]]["path"]).read_text()
                )
                record.update(
                    goal=chosen,
                    goal_outcome={k: outcome[k] for k in ("solved", "examples")},
                )
            record_round(root, record)
            state["rounds"].append(record)
            state.update(status="awaiting_owner" if report["passed"] else "ready")
            atomic_write(root / "state.json", canonical(state))
            if report["passed"]:
                return state
        state["status"] = "budget_complete"
        atomic_write(root / "state.json", canonical(state))
        return state
    except Exception as exc:
        if (root / "state.json").exists():
            failed = json.loads((root / "state.json").read_text())
            failed.update(
                status=(
                    "awaiting_dispatch"
                    if failed.get("dispatch_required")
                    and failed.get("status") == "awaiting_dispatch"
                    else "stopped"
                    if isinstance(exc, (InterruptedError, ResourceDeferred))
                    else "failed"
                ),
                error=str(exc),
            )
            atomic_write(root / "state.json", canonical(failed))
        raise
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("create")
    for field in ("root", "config", "source", "audit", "baseline"):
        p.add_argument("--" + field, required=True)
    for name, default in (
        ("rounds", 3),
        ("steps", 100),
        ("count", 60),
        ("maze-size", 3),
        ("switch-size", 4),
        ("seconds", 600),
    ):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--adaptive-goals", action="store_true")
    p = sub.add_parser("run")
    p.add_argument("--root", required=True)
    p.add_argument("--registry", required=True)
    p.add_argument("--dispatch-config")
    p.add_argument("--dispatch-home")
    p.add_argument("--dispatch-worker")
    p.add_argument("--usd-socket")
    p.add_argument("--watch-dispatch", action="store_true")
    p.add_argument("--wait-seconds", type=int, default=600)
    args = vars(parser.parse_args())

    def terminate(*_):
        # Unwinds like an owner stop: finally blocks thaw and end the stage,
        # and run() records the cycle as "stopped".
        raise InterruptedError("SIGTERM")

    signal.signal(signal.SIGTERM, terminate)
    operation = args.pop("command")
    if operation == "run":
        watch = args.pop("watch_dispatch")
        wait_seconds = args.pop("wait_seconds")
        if not 1 <= wait_seconds <= 86400:
            parser.error("Dispatch wait budget must be 1..86400 seconds")
        fields = [
            args.pop(name)
            for name in (
                "dispatch_config",
                "dispatch_home",
                "dispatch_worker",
                "usd_socket",
            )
        ]
        if any(fields):
            if not all(fields):
                parser.error("All four dispatch settings are required")
            from .cycle_dispatch import DistributedTraining

            args["distributed"] = DistributedTraining(*fields)
        if watch and not args.get("distributed"):
            parser.error("Watching requires USD dispatch settings")
        deadline = time.monotonic() + wait_seconds
        while True:
            result = run(**args)
            if (
                not watch
                or result["status"] != "awaiting_dispatch"
                or time.monotonic() >= deadline
            ):
                break
            time.sleep(min(5, max(0, deadline - time.monotonic())))
        print(json.dumps(result, indent=2))
        return
    print(
        json.dumps(create(**args) if operation == "create" else run(**args), indent=2)
    )


if __name__ == "__main__":
    main()

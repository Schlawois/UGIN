"""Owner-reviewed architecture branches; never replace a live plan or activate a model."""

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .common import atomic_write, canonical
from .modeldata import Dataset, file_digest


def read(path, maximum=2 * 1024**2):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > maximum:
        raise ValueError("Expected a bounded regular evidence file")
    return json.loads(path.read_text())


def write(path, value):
    atomic_write(path, canonical(value))


def inside(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError("Evidence path must be relative")
    path = root / relative
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Evidence escaped its folder")
    return path


def snapshot(source, destination, expected=None, maximum=512 * 1024**2):
    source = Path(source)
    if source.is_symlink() or not source.is_file() or source.stat().st_size > maximum:
        raise ValueError("Expected a bounded regular source artifact")
    before = file_digest(source)
    if expected is not None and before != expected:
        raise ValueError("Source artifact differs from recorded evidence")
    with source.open("rb") as src, destination.open("xb") as dst:
        copied = 0
        while chunk := src.read(1024**2):
            copied += len(chunk)
            if copied > maximum:
                raise ValueError("Source artifact exceeded its budget")
            dst.write(chunk)
        dst.flush()
        os.fsync(dst.fileno())
    if file_digest(destination) != before or file_digest(source) != before:
        raise ValueError("Source changed during snapshot")
    return before


def publish(staged, target):
    """Linux atomic directory publication without overwriting any existing target."""
    library = ctypes.CDLL(None, use_errno=True)
    rename = library.renameat2
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(staged), -100, os.fsencode(target), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))


@contextmanager
def locked(root):
    import fcntl

    with (root / "flow.lock").open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def validate(root):
    root = Path(root).resolve()
    plan = read(root / "flow.json")
    if file_digest(root / "flow.json") != (root / "flow.sha256").read_text().strip():
        raise ValueError("Architecture flow plan changed")
    for name, digest in plan["artifacts"].items():
        if file_digest(inside(root, name)) != digest:
            raise ValueError("Frozen architecture evidence changed: " + name)
    return plan


def prepare(
    from_learning_home, round_record, graph_trial, independent_audit, registry, output
):
    """Freeze a completed round and selected fresh graph without granting training."""
    from .learningplan import plan_at
    from .lineage import contains_family, parse
    from .modelbundle import bundle_lineage, inspect_bundle
    from .modeltypes import configuration

    home = Path(from_learning_home).resolve()
    parent_plan = plan_at(home)
    if round_record not in read(home / "state.json")["rounds"]:
        raise ValueError(
            "Architecture source must be a recorded completed learning round"
        )
    source_trial = Path(graph_trial)
    if ".." in source_trial.parts or source_trial.is_symlink():
        raise ValueError("Selected graph trial must be a direct regular directory")
    trial = source_trial.resolve()
    exploration_path = None
    if round_record.get("exploration_report"):
        exploration_path = inside(home, round_record["exploration_report"])
        if file_digest(exploration_path) != round_record["exploration_report_sha256"]:
            raise ValueError("Recorded architecture exploration changed")
        exploration = read(exploration_path)["architecture_search"]
        selection = exploration.get("selected")
        name = selection.get("trial") if isinstance(selection, dict) else None
        if not isinstance(name, str) or not re.fullmatch(r"trial-[0-9]{3,}", name):
            raise ValueError("Recorded selected graph trial must be a plain trial name")
        graph_root = exploration_path.parent / "graphs"
        expected = inside(graph_root, name)
        if graph_root.is_symlink() or trial != expected.resolve():
            raise ValueError("Selected graph escaped its recorded exploration")
    candidate_report = read(trial / "report.json")
    experiment = read(trial / "experiment.json")
    search = read(trial.parent / "search-report.json")
    selected = search.get("selected")
    if (
        not isinstance(selected, dict)
        or not isinstance(selected.get("trial"), str)
        or not re.fullmatch(r"trial-[0-9]{3,}", selected["trial"])
        or selected["trial"] != trial.name
        or selected["candidate_sha256"] != candidate_report["candidate_sha256"]
        or candidate_report["status"] != "completed"
        or experiment["initialization"] != "own_random"
        or experiment["steps"] != candidate_report["steps"]
        or experiment["data_sha256"] != candidate_report["data_sha256"]
    ):
        raise ValueError(
            "Graph is not the completed validation-selected fresh candidate"
        )
    if exploration_path is not None and search != exploration:
        raise ValueError("Graph search differs from its recorded exploration")
    cfg = {
        "kind": "graph",
        "context": experiment["graph"]["context"],
        "spec": experiment["graph"],
    }
    configuration(cfg).validate()
    if cfg["context"] < 192:
        raise ValueError("Architecture continuation requires curriculum context >= 192")
    parent_bundle = inside(home, round_record["bundle"])
    parent_report = inside(home, round_record["report"])
    parent_review = read(parent_report)
    required_domains = sorted(parent_review["candidate"]["domains"])
    if not required_domains:
        raise ValueError("Parent review must record its assessed domain coverage")
    parent_metadata, _ = inspect_bundle(parent_bundle)
    ancestry = bundle_lineage(parent_bundle)
    if not parent_metadata["history_complete"] or not parse(ancestry)[2]:
        raise ValueError(
            "Parent needs complete family lineage; migrate with the actual ancestral datasets first"
        )
    data = parent_report.parent.parent / "data.sqlite"
    if parent_review["data_sha256"] != candidate_report["data_sha256"]:
        raise ValueError("Architecture experiment used another round's data")
    audit = Path(independent_audit)
    with_audit = Dataset(
        audit, "validation", min(cfg["context"], parent_metadata["config"]["context"])
    )
    try:
        # Audit must be novel to both parent and candidate; Registry checks the latter.
        for (family,) in with_audit.db.execute("SELECT DISTINCT family FROM samples"):
            if contains_family(ancestry, family):
                raise ValueError(
                    "Independent audit family was already exposed to the parent"
                )
    finally:
        with_audit.close()
    registry = Path(registry).resolve()
    if (registry / "active.json").exists():
        raise ValueError(
            "Use a separate empty reference registry, not the active main registry"
        )
    output = Path(output).resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".architecture-flow-", dir=output.parent))
    try:
        artifacts = {}
        if exploration_path is not None:
            artifacts["exploration-review.json"] = snapshot(
                exploration_path,
                staging / "exploration-review.json",
                round_record["exploration_report_sha256"],
            )
        for name, source, expected in (
            ("parent.npz", parent_bundle, round_record["bundle_sha256"]),
            ("parent-review.json", parent_report, round_record["report_sha256"]),
            (
                "candidate.ugraph",
                trial / "candidate.ugraph",
                candidate_report["candidate_sha256"],
            ),
            ("training.sqlite", data, candidate_report["data_sha256"]),
            ("audit.sqlite", audit, None),
            ("graph-review.json", trial / "report.json", None),
            ("graph-experiment.json", trial / "experiment.json", None),
            ("graph-search.json", trial.parent / "search-report.json", None),
        ):
            artifacts[name] = snapshot(source, staging / name, expected)
        write(staging / "config.json", cfg)
        artifacts["config.json"] = file_digest(staging / "config.json")
        plan = {
            "schema": 1,
            "artifacts": artifacts,
            "parent_home": str(home),
            "parent_plan": parent_plan,
            "parent_round": round_record,
            "registry": str(registry),
            "steps": candidate_report["steps"],
            "required_domains": required_domains,
            "origin": "fresh_graph_compared_to_parent_without_inherited_weights",
        }
        write(staging / "flow.json", plan)
        (staging / "flow.sha256").write_text(file_digest(staging / "flow.json") + "\n")
        write(
            staging / "state.json",
            {
                "phase": "prepared",
                "training_started": False,
                "main_model_activated": False,
            },
        )
        publish(staging, output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {"flow": str(output), "phase": "prepared", "training_started": False}


def convert(root, output):
    """Fixed bounded producer; selected graph data cannot supply executable code."""
    import torch

    from .graphmodel import load_graph
    from .lineage import attach, from_datasets
    from .modeltrain import save_checkpoint

    root = Path(root).resolve()
    plan = validate(root)
    torch.set_num_threads(1)
    model, metadata = load_graph(root / "candidate.ugraph")
    if (
        metadata["steps"] != plan["steps"]
        or metadata["data_sha256"] != plan["artifacts"]["training.sqlite"]
    ):
        raise ValueError("Selected graph training evidence differs")
    if model.config.spec != read(root / "config.json")["spec"]:
        raise ValueError("Selected graph architecture differs")
    attach(model, from_datasets([root / "training.sqlite"]), True)
    save_checkpoint(
        Path(output),
        model,
        None,
        plan["steps"],
        metadata["data_sha256"],
        {"origin": "fresh_graph_lab_export", "optimizer_reset": True},
        torch.Generator().manual_seed(271),
    )


def assess(root, seconds=120, memory_mib=4096, limit=128):
    from .modeldeploy import Registry, comparison_allowed

    root = Path(root).resolve()
    with locked(root):
        plan = validate(root)
        state = read(root / "state.json")
        if state["phase"] in ("reviewed", "rejected", "accepted"):
            return state
        attempt = Path(tempfile.mkdtemp(prefix="assessment-", dir=root))
        checkpoint = attempt / "candidate.pt"
        with (attempt / "convert.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ugin.architectureflow",
                    "convert",
                    "--root",
                    str(root),
                    "--output",
                    str(checkpoint),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=60,
                shell=False,
                check=True,
                env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
            )
        registry = Registry(plan["registry"])
        report = registry.assess(
            checkpoint,
            root / "training.sqlite",
            root / "audit.sqlite",
            reference_baseline=root / "parent.npz",
            expected_config=read(root / "config.json"),
            expected_steps=plan["steps"],
            seconds=seconds,
            memory_mib=memory_mib,
            limit=limit,
        )
        report["required_domains"] = plan["required_domains"]
        report["passed"] = bool(report["passed"] and comparison_allowed(report))
        validate(root)
        write(attempt / "assessment.json", report)
        bundle = registry.root / "reviews" / report["review"] / "model.npz"
        snapshot(bundle, attempt / "initializer.npz", report["bundle_sha256"])
        state = {
            "phase": "reviewed" if report["passed"] else "rejected",
            "assessment": str((attempt / "assessment.json").relative_to(root)),
            "assessment_sha256": file_digest(attempt / "assessment.json"),
            "initializer": str((attempt / "initializer.npz").relative_to(root)),
            "initializer_sha256": file_digest(attempt / "initializer.npz"),
            "checkpoint_sha256": file_digest(checkpoint),
            "training_started": False,
            "main_model_activated": False,
        }
        write(root / "state.json", state)
        return state


def accept(root, destination, rounds=8, steps=100, device="cpu"):
    from .learningplan import initialize, plan_at
    from .modeldeploy import comparison_allowed

    root = Path(root).resolve()
    destination = Path(destination).resolve()
    with locked(root):
        plan = validate(root)
        state = read(root / "state.json")
        if state["phase"] not in ("reviewed", "accepted"):
            raise ValueError(
                "Architecture must pass independent parent comparison before owner acceptance"
            )
        assessment = inside(root, state["assessment"])
        initializer = inside(root, state["initializer"])
        if (
            file_digest(assessment) != state["assessment_sha256"]
            or file_digest(initializer) != state["initializer_sha256"]
        ):
            raise ValueError("Reviewed architecture evidence changed")
        report = read(assessment)
        if (
            not report["passed"]
            or not comparison_allowed(report)
            or any(
                report[key] != value
                for key, value in {
                    "baseline_kind": "reference_bundle",
                    "baseline_sha256": plan["artifacts"]["parent.npz"],
                    "candidate_sha256": state["checkpoint_sha256"],
                    "training_sha256": plan["artifacts"]["training.sqlite"],
                    "audit_sha256": plan["artifacts"]["audit.sqlite"],
                    "bundle_sha256": state["initializer_sha256"],
                    "config": read(root / "config.json"),
                    "steps": plan["steps"],
                    "required_domains": plan["required_domains"],
                }.items()
            )
        ):
            raise ValueError(
                "Independent architecture verdict no longer matches frozen evidence"
            )
        origin = {
            "schema": 1,
            "flow_sha256": file_digest(root / "flow.json"),
            "parent_bundle_sha256": plan["artifacts"]["parent.npz"],
            "assessment_sha256": state["assessment_sha256"],
            "initializer_sha256": state["initializer_sha256"],
            "owner_accepted": True,
            "main_model_activated": False,
        }

        def verify_branch():
            branch_plan = plan_at(destination)
            if (
                read(destination / "architecture-origin.json") != origin
                or branch_plan.get("initialize_sha256") != state["initializer_sha256"]
                or branch_plan["config_sha256"] != plan["artifacts"]["config.json"]
            ):
                raise ValueError("Architecture branch provenance changed")
            return branch_plan

        if state["phase"] == "accepted":
            if state["branch"] != str(destination):
                raise ValueError("Flow already accepted into another or changed branch")
            verify_branch()
            return state
        if destination.exists() or destination.is_symlink():
            # Recover publication followed by a crash before the flow state commit.
            if (
                destination.is_symlink()
                or not (destination / "architecture-origin.json").is_file()
            ):
                raise FileExistsError(destination)
            branch_plan = verify_branch()
            if any(
                branch_plan[key] != value
                for key, value in {
                    "rounds": rounds,
                    "steps": steps,
                    "device": device,
                }.items()
            ):
                raise FileExistsError("Existing branch has different owner budgets")
            state.update(phase="accepted", branch=str(destination))
            write(root / "state.json", state)
            return state
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(prefix=".architecture-branch-", dir=destination.parent)
        )
        staging.rmdir()  # initialize requires a new path; publication remains atomic.
        try:
            parent = plan["parent_plan"]
            initialize(
                staging,
                rounds=rounds,
                steps=steps,
                max_level=parent["max_level"],
                device=device,
                config=root / "config.json",
                initializer=initializer,
                strategy_mode=parent.get("strategy_mode", "controlled"),
                meta_steps=parent.get("meta_steps", 2),
            )
            write(staging / "architecture-origin.json", origin)
            publish(staging, destination)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        state.update(phase="accepted", branch=str(destination))
        write(root / "state.json", state)
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    item = sub.add_parser("prepare")
    for name in (
        "from-learning-home",
        "round-record",
        "graph-trial",
        "independent-audit",
        "registry",
        "output",
    ):
        item.add_argument("--" + name, required=True)
    item = sub.add_parser("assess")
    item.add_argument("--root", required=True)
    item.add_argument("--seconds", type=int, default=120)
    item.add_argument("--memory-mib", type=int, default=4096)
    item.add_argument("--limit", type=int, default=128)
    item = sub.add_parser("accept")
    item.add_argument("--root", required=True)
    item.add_argument("--destination", required=True)
    item.add_argument("--rounds", type=int, default=8)
    item.add_argument("--steps", type=int, default=100)
    item.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    item = sub.add_parser("convert", help=argparse.SUPPRESS)
    item.add_argument("--root", required=True)
    item.add_argument("--output", required=True)
    args = vars(parser.parse_args())
    operation = args.pop("command")
    if operation == "prepare":
        args["round_record"] = read(args["round_record"])
    result = {
        "prepare": prepare,
        "assess": assess,
        "accept": accept,
        "convert": convert,
    }[operation](**args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

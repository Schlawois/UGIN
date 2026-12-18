"""Owner-configured links between learning, research, code and architecture.

All referenced inputs are snapshotted. Nothing here grants approval or starts
a newly accepted architecture branch without an explicit owner command.
"""

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

from .common import canonical, rpc
from .trainservice import digest, initialize_directory, read, write


def setup(home, source, reference=None):
    source = Path(source)
    if source.is_symlink() or not source.is_file() or source.stat().st_size > 60000:
        raise ValueError("Expected a bounded regular workflow profile")
    value = read(source)
    if (
        not isinstance(value, dict)
        or set(value)
        != {
            "schema",
            "usd_socket",
            "research_learning",
            "code",
            "architecture",
            "distributed",
        }
        or value["schema"] != 1
    ):
        raise ValueError("Explicit complete workflow schema required")
    if type(value["research_learning"]) is not bool:
        raise ValueError("Research learning must be an explicit boolean")
    socket = value["usd_socket"]
    if socket is not None and (
        not isinstance(socket, str) or not Path(socket).is_absolute()
    ):
        raise ValueError("USD socket must be an explicit absolute local path")
    if (
        value["research_learning"] or value["code"] or value["distributed"]
    ) and not socket:
        raise ValueError("This workflow requires an independent USD endpoint")
    if (value["research_learning"] or value["code"]) and not reference:
        raise ValueError("Research/code feedback needs an independent reference suite")
    home = Path(home)
    folder = home / "workflow"
    folder.mkdir()
    manifest = {}

    def copy(source, name, maximum):
        source = Path(source)
        if (
            source.is_symlink()
            or not source.is_file()
            or source.stat().st_size > maximum
        ):
            raise ValueError("Expected a bounded regular workflow input")
        before = digest(source)
        shutil.copyfile(source, folder / name)
        if digest(source) != before or digest(folder / name) != before:
            raise ValueError("Workflow input changed during snapshot")
        manifest[name] = before
        return name

    code = value["code"]
    if code is not None:
        from .codecompare import reference_suite, source_file
        from .experiments import TICKETS

        if (
            not isinstance(code, dict)
            or set(code)
            != {"baseline", "training", "ticket", "synthesize", "require_gain"}
            or code["ticket"] not in TICKETS
            or type(code["synthesize"]) is not bool
            or type(code["require_gain"]) is not bool
        ):
            raise ValueError("Invalid bounded code improvement profile")
        source_file(code["baseline"])
        training = read(code["training"])
        reference_suite(training)
        final = read(reference)
        training_inputs = {canonical(case["input"]) for case in training["cases"]}
        if training_inputs & {canonical(case["input"]) for case in final["cases"]}:
            raise ValueError(
                "Code search examples and independent reference inputs must be disjoint"
            )
        code = dict(
            code,
            baseline=copy(code["baseline"], "baseline.py", 8000),
            training=copy(code["training"], "code-training.json", 60000),
        )
    architecture = value["architecture"]
    if architecture is not None:
        if not isinstance(architecture, dict) or set(architecture) != {"audit"}:
            raise ValueError(
                "Architecture workflow requires an explicit independent audit"
            )
        architecture = {
            "audit": copy(
                architecture["audit"], "architecture-audit.sqlite", 512 * 1024**2
            )
        }
    distributed = value["distributed"]
    if distributed is not None:
        if (
            not isinstance(distributed, dict)
            or set(distributed) != {"config_root", "queue_home", "worker", "audit"}
            or not isinstance(distributed["worker"], str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", distributed["worker"])
        ):
            raise ValueError("Invalid concrete worker workflow")
        if any(
            not isinstance(distributed[key], str)
            or not Path(distributed[key]).is_absolute()
            for key in ("config_root", "queue_home")
        ):
            raise ValueError("Coordinator paths must be absolute")
        distributed = dict(
            distributed,
            audit=copy(distributed["audit"], "worker-audit.sqlite", 512 * 1024**2),
        )
    profile = dict(
        value,
        code=code,
        architecture=architecture,
        distributed=distributed,
        inputs=manifest,
    )
    write(folder / "profile.json", profile)
    return digest(folder / "profile.json")


def profile_at(home, plan):
    if not plan.get("workflow_sha256"):
        return None
    folder = Path(home) / "workflow"
    if digest(folder / "profile.json") != plan["workflow_sha256"]:
        raise ValueError("Learning workflow profile changed")
    profile = read(folder / "profile.json")
    for name, expected in profile["inputs"].items():
        path = folder / name
        if Path(name).name != name or path.is_symlink() or digest(path) != expected:
            raise ValueError("Learning workflow input changed")
    return profile


def research_rows(home, plan, transport=rpc):
    from .studyflow import approved_rows

    profile = profile_at(home, plan)
    if not profile or not profile["research_learning"]:
        return [], []
    rows, records, approved_folders = [], [], []
    for folder in sorted((Path(home) / "research-datasets").glob("*")):
        if not folder.is_dir() or not (folder / "state.json").is_file():
            continue
        state = read(folder / "state.json")
        if state["status"] != "approved":
            continue
        approved_folders.append((folder, state))
    active = {}
    for start in range(0, len(approved_folders), 256):
        identifiers = [
            state["request"] for _, state in approved_folders[start : start + 256]
        ]
        response = transport(
            profile["usd_socket"], "datasets.check", {"ids": identifiers}
        )
        values = response["datasets"]
        if len(values) != len(identifiers) or {row["id"] for row in values} != set(
            identifiers
        ):
            raise ValueError("Incomplete live research dataset permission check")
        active.update({row["id"]: row for row in values})
    for folder, state in approved_folders:
        approved = approved_rows(
            folder, profile["usd_socket"], transport, active=active
        )
        rows.extend(approved)
        records.append(
            {"request": state["request"], "snapshot_sha256": state["approved_sha256"]}
        )
    return rows, records


def tick(home, plan, transport=rpc):
    """Advance already prepared owner-gated flows; never approve them."""
    from . import codeflow, studyflow

    home = Path(home)
    profile = profile_at(home, plan)
    if not profile:
        return {"enabled": False}
    result: dict[str, Any] = {
        "enabled": True,
        "datasets": [],
        "code": [],
        "architectures": [],
        "issues": [],
    }
    reference = home / "research-reference.json"
    learner = read(home / "state.json")
    code = profile["code"]
    if code and code["synthesize"]:
        from .code_search import inspect as inspect_search
        from .code_search import search
        from .researchlab import ResearchLab

        identifier = (
            learner["rounds"][-1]["bundle_sha256"] if learner["rounds"] else "initial"
        )
        destination = home / "code-search" / identifier
        if not destination.exists():
            previous = sorted((home / "code-search").glob("*/selection.json"))
            search(
                home / "workflow" / code["baseline"],
                home / "workflow" / code["training"],
                destination,
                home / "research",
                prior=previous[-1].parent if previous else None,
            )
        found = inspect_search(destination)
        if found.get("proposal_id"):
            ResearchLab(home / "research").run_pending(reference, budget=1)
        result["synthesis"] = {
            "origin": found["origin"],
            "status": found["status"],
            "proposal": found.get("proposal_id"),
        }
    proposals = sorted((home / "research").glob("*/proposal.json"))
    cursor_path = home / "workflow-cursor.json"
    cursor = read(cursor_path).get("proposal", "") if cursor_path.exists() else ""
    # Bound each tick while rotating over the whole queue. Terminal or invalid
    # early proposals must never starve subsequently generated research.
    proposal_budget = 8 if profile["code"] and profile["research_learning"] else 16
    proposals = (
        [p for p in proposals if p.parent.name > cursor]
        + [p for p in proposals if p.parent.name <= cursor]
    )[:proposal_budget]
    if profile["research_learning"]:
        for proposal in proposals:
            destination = home / "research-datasets" / proposal.parent.name
            if not (destination / "profile.json").is_file():
                try:
                    initialize_directory(
                        studyflow.prepare,
                        destination,
                        home / "research",
                        proposal.parent.name,
                        reference,
                        complete_marker="profile.json",
                        context=read(home / "config.json")["context"],
                    )
                except ValueError as exc:
                    result["issues"].append(
                        {"proposal": proposal.parent.name, "dataset": str(exc)}
                    )
                    continue
            state = read(destination / "state.json")
            # Active permissions are checked together immediately before data
            # preparation. Terminal flows need no extra per-proposal RPC here.
            if state["status"] not in ("approved", "rejected", "needs_inspection"):
                state = studyflow.advance(destination, profile["usd_socket"], transport)
            result["datasets"].append(
                {"proposal": proposal.parent.name, "status": state["status"]}
            )
    if profile["code"]:
        code = profile["code"]
        for proposal in proposals:
            destination = home / "code-flows" / proposal.parent.name
            if not (destination / "profile.json").is_file():
                try:
                    initialize_directory(
                        codeflow.prepare,
                        destination,
                        home / "research",
                        proposal.parent.name,
                        home / "workflow" / code["baseline"],
                        reference,
                        code["ticket"],
                        complete_marker="profile.json",
                        require_gain=code["require_gain"],
                    )
                except ValueError as exc:
                    result["issues"].append(
                        {"proposal": proposal.parent.name, "code": str(exc)}
                    )
                    continue
            state = codeflow.advance(destination, profile["usd_socket"], transport)
            result["code"].append(
                {"proposal": proposal.parent.name, "status": state["status"]}
            )
    if profile["architecture"]:
        from . import architectureflow

        for index, record in enumerate(learner["rounds"]):
            if not record.get("exploration_report"):
                continue
            report_path = home / record["exploration_report"]
            if (
                not report_path.resolve().is_relative_to(home.resolve())
                or digest(report_path) != record["exploration_report_sha256"]
            ):
                raise ValueError("Architecture discovery report changed")
            exploration = read(report_path)
            selected = exploration["architecture_search"]["selected"]
            if not selected:
                continue
            key = str(index) + "-" + record["bundle_sha256"]
            destination = home / "architecture-flows" / key
            if not (destination / "flow.sha256").is_file():

                def prepare_branch(target):
                    return architectureflow.prepare(
                        home,
                        record,
                        report_path.parent / "graphs" / selected["trial"],
                        home / "workflow" / profile["architecture"]["audit"],
                        home / "architecture-reviews" / key,
                        target,
                    )

                try:
                    initialize_directory(
                        prepare_branch, destination, complete_marker="flow.sha256"
                    )
                except ValueError as exc:
                    result["issues"].append({"round": index, "architecture": str(exc)})
                    continue
            assessed = architectureflow.assess(destination)
            result["architectures"].append(
                {
                    "round": index,
                    "flow": str(destination.relative_to(home)),
                    "phase": assessed["phase"],
                }
            )
    if proposals:
        write(cursor_path, {"proposal": proposals[-1].parent.name})
    write(home / "workflow-status.json", result)
    return result


def main():
    from .learningplan import plan_at

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", required=True)
    args = parser.parse_args()
    home = Path(args.home).resolve()
    print(json.dumps(tick(home, plan_at(home)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

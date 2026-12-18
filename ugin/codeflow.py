"""Persistent owner-mapped solver comparison and USD extension handoff.

Never approves, installs or executes an extension in the host process. An
uncertain mutating RPC outcome requires inspection, not an automatic retry.
"""

import argparse
import hashlib
import json
import re
from typing import Any

from .codecompare import compare, reference_suite, source_file
from .common import atomic_write, rpc
from .experiments import TICKETS
from .researchlab import encoded, private_location, read_json, validate_proposal


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    atomic_write(path, encoded(value))


def identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) is not None


def mapped_suite(suite, ticket):
    reference_suite(suite)
    if ticket not in TICKETS:
        raise ValueError("Owner mapping requires an existing USD program ticket")
    for case in suite["cases"]:
        values = case["input"]
        if not isinstance(values, list) or not 1 <= len(values) <= 32:
            raise ValueError("Ticket mapping requires bounded list inputs")
        expected: Any
        if ticket == "logic_and":
            if any(type(v) is not bool for v in values):
                raise ValueError("logic_and references require boolean inputs")
            expected = all(values)
        else:
            if any(type(v) is not int or abs(v) > 1000000 for v in values):
                raise ValueError("Numeric ticket references require bounded integers")
            if ticket == "addition":
                expected = sum(values)
            elif ticket == "sort":
                expected = sorted(values)
            else:
                if len(values) != 2:
                    raise ValueError("multiplication references require two inputs")
                expected = values[0] * values[1]
        if encoded(expected) != encoded(case["expected"]):
            raise ValueError("Reference answers do not match the owner ticket")


def prepare(
    root,
    research_root,
    proposal_id,
    baseline,
    suite,
    ticket,
    filename=None,
    require_gain=True,
):
    if not identifier(proposal_id) or type(require_gain) is not bool:
        raise ValueError("Invalid proposal or explicit comparison criterion")
    research = private_location(research_root) / proposal_id
    if research.is_symlink() or not research.is_dir():
        raise ValueError("Unknown research proposal")
    proposal_record, proposal_sha = read_json(research / "proposal.json", 24000)
    proposal = validate_proposal(proposal_record["proposal"])
    baseline_source, baseline_sha = source_file(baseline)
    reference, original_suite_sha = read_json(private_location(suite), 60000)
    mapped_suite(reference, ticket)
    # ResearchLab uses the original reference bytes; snapshots below are canonical.
    proof = None
    for path in sorted(research.glob("review-*/report.json")):
        candidate_proof, _ = read_json(path, 12000)
        if (
            candidate_proof.get("status") == "supported_on_reference"
            and candidate_proof.get("proposal_sha256") == proposal_sha
            and candidate_proof.get("reference_sha256") == original_suite_sha
            and candidate_proof.get("solver_correct") == len(reference["cases"])
            and candidate_proof.get("verifier_false_positive") == 0
            and candidate_proof.get("verifier_false_negative") == 0
        ):
            proof = candidate_proof
            break
    if proof is None:
        raise ValueError("Proposal requires a supported independent ResearchLab review")
    filename = filename or ("solver_" + proposal_id + ".py")
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}\.py", filename):
        raise ValueError("Invalid new extension filename")
    root = private_location(root)
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    snapshots = {
        "candidate.py": proposal["solver"].encode(),
        "baseline.py": baseline_source.encode(),
        "reference.json": encoded(reference),
        "proposal.json": encoded(proposal_record),
        "research-review.json": encoded(proof),
    }
    for name, data in snapshots.items():
        atomic_write(root / name, data, mode=0o400)
    profile = {
        "schema": 1,
        "proposal_id": proposal_id,
        "proposal_sha256": proposal_sha,
        "baseline_sha256": baseline_sha,
        "source_sha256": sha(snapshots["candidate.py"]),
        "ticket": ticket,
        "filename": filename,
        "require_gain": require_gain,
        "snapshots": {name: sha(data) for name, data in snapshots.items()},
    }
    atomic_write(root / "profile.json", encoded(profile), mode=0o400)
    state = {
        "schema": 1,
        "status": "prepared",
        "profile_sha256": sha(encoded(profile)),
        "permissions_granted_by_flow": False,
        "host_code_applied_by_flow": False,
    }
    write(root / "state.json", state)
    return state


def inspect(root):
    root = private_location(root)
    state, _ = read_json(root / "state.json", 20000)
    profile, digest = read_json(root / "profile.json", 12000)
    if (
        state.get("schema") != 1
        or profile.get("schema") != 1
        or digest != state["profile_sha256"]
    ):
        raise ValueError("Codeflow profile changed")
    expected_names = {
        "candidate.py",
        "baseline.py",
        "reference.json",
        "proposal.json",
        "research-review.json",
    }
    if set(profile["snapshots"]) != expected_names:
        raise ValueError("Invalid codeflow snapshot manifest")
    for name, expected in profile["snapshots"].items():
        path = root / name
        if path.is_symlink() or sha(path.read_bytes()) != expected:
            raise ValueError("Codeflow input changed: " + name)
    for name, field in (
        ("comparison/report.json", "comparison_sha256"),
        ("experiment.json", "experiment_sha256"),
        ("request.json", "request_sha256"),
        ("handoff.json", "handoff_sha256"),
    ):
        if field in state:
            path = root / name
            if path.is_symlink() or sha(path.read_bytes()) != state[field]:
                raise ValueError("Codeflow evidence changed: " + name)
    return root, state, profile


def advance(root, socket, transport=rpc):
    root = private_location(root)
    from .flowlock import acquire

    lock = acquire(root / "advance.lease")
    polling = False
    try:
        root, state, profile = inspect(root)
        if not isinstance(socket, str) or not socket:
            raise ValueError("USD endpoint required")
        if state.get("socket", socket) != socket:
            raise ValueError("USD endpoint changed")
        state["socket"] = socket
        if state["status"] in {"rejected", "applied", "needs_inspection"}:
            return state
        if state["status"] in {"experiment_inflight", "request_inflight", "comparing"}:
            state.update(
                status="needs_inspection",
                reason="Interrupted operation; inspect before further work",
            )
            write(root / "state.json", state)
            return state
        if state["status"] == "prepared":
            state["status"] = "comparing"
            write(root / "state.json", state)
            result = compare(
                root / "baseline.py",
                root / "candidate.py",
                root / "reference.json",
                root / "comparison",
            )
            if (
                result["candidate_sha256"] != profile["source_sha256"]
                or result["baseline_sha256"] != profile["baseline_sha256"]
                or result["reference_sha256"] != profile["snapshots"]["reference.json"]
            ):
                raise ValueError("Comparison differs from the fixed owner mapping")
            state["comparison_sha256"] = sha(
                (root / "comparison/report.json").read_bytes()
            )
            eligible = (
                result["passed"]
                if profile["require_gain"]
                else result["correctness_passed"]
            )
            state["status"] = "compared" if eligible else "rejected"
            state["comparison_status"] = result["status"]
            write(root / "state.json", state)
            if not eligible:
                return state
        if state["status"] == "compared":
            inspect(root)
            state["status"] = "experiment_inflight"
            write(root / "state.json", state)
            response = transport(
                socket,
                "experiment.run",
                {
                    "source": (root / "candidate.py").read_text(),
                    "ticket": profile["ticket"],
                },
            )
            if (
                not identifier(response.get("experiment"))
                or response["report"]["source_sha256"] != profile["source_sha256"]
                or response["report"].get("ticket") != profile["ticket"]
            ):
                raise ValueError(
                    "USD experiment differs from the compared source/ticket"
                )
            write(root / "experiment.json", response)
            state["experiment_sha256"] = sha((root / "experiment.json").read_bytes())
            state["experiment"] = response["experiment"]
            state["status"] = (
                "experiment_passed"
                if response["report"]["passed"] is True
                else "rejected"
            )
            write(root / "state.json", state)
            if state["status"] == "rejected":
                return state
        if state["status"] == "experiment_passed":
            inspect(root)
            # Local linkage binds comparison, independent USD experiment and request.
            request = {
                "action": "code.install",
                "params": {
                    "source": (root / "candidate.py").read_text(),
                    "experiment": state["experiment"],
                    "sha256": profile["source_sha256"],
                    "filename": profile["filename"],
                },
            }
            write(root / "request.json", request)
            state["request_sha256"] = sha((root / "request.json").read_bytes())
            write(
                root / "handoff.json",
                {
                    "schema": 1,
                    "profile_sha256": state["profile_sha256"],
                    "source_sha256": profile["source_sha256"],
                    "comparison_sha256": state["comparison_sha256"],
                    "experiment_sha256": state["experiment_sha256"],
                    "experiment": state["experiment"],
                    "request_sha256": state["request_sha256"],
                },
            )
            state["handoff_sha256"] = sha((root / "handoff.json").read_bytes())
            state["status"] = "request_inflight"
            write(root / "state.json", state)
            response = transport(socket, "request", request)
            if not identifier(response.get("request")):
                raise ValueError("Invalid USD request receipt")
            state.update(request=response["request"], status="pending")
            write(root / "state.json", state)
            return state
        if state["status"] in {"pending", "awaiting_admin_apply"}:
            polling = True
            response = transport(
                socket, "request.status", {"request": state["request"]}
            )
            polling = False
            status = response["status"]
            state["usd_status"] = status
            if status in {"pending", "challenged", "executing"}:
                state["status"] = "pending"
            elif status == "admin_worker_pending":
                state["status"] = "awaiting_admin_apply"
            elif status == "angewendet":
                state["status"] = "applied"
            elif status in {
                "abgelehnt",
                "abgelehnt_timeout",
                "gesperrt",
                "fehlgeschlagen_nicht_wiederholen",
            }:
                state["status"] = "rejected"
            else:
                state.update(
                    status="needs_inspection", reason="Unknown USD installation state"
                )
            write(root / "state.json", state)
            return state
        raise ValueError("Unknown codeflow state")
    except Exception as exc:
        path = root / "state.json"
        if path.is_file():
            current, _ = read_json(path, 20000)
            # Read-only status polling can safely be retried; mutating outcomes cannot.
            if not polling:
                current["status"] = "needs_inspection"
            current["error"] = type(exc).__name__ + ": " + str(exc)[:1200]
            write(path, current)
            return current
        raise
    finally:
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    item = sub.add_parser("prepare")
    for name in ("root", "research-root", "proposal-id", "baseline", "suite", "ticket"):
        item.add_argument("--" + name, required=True)
    item.add_argument("--filename")
    item.add_argument("--allow-correct-without-speed-gain", action="store_true")
    item = sub.add_parser("advance")
    item.add_argument("--root", required=True)
    item.add_argument("--socket", required=True)
    item = sub.add_parser("status")
    item.add_argument("--root", required=True)
    args = vars(parser.parse_args())
    operation = args.pop("operation")
    if operation == "prepare":
        args["require_gain"] = not args.pop("allow_correct_without_speed_gain")
        result = prepare(**args)
    elif operation == "advance":
        result = advance(**args)
    else:
        result = inspect(args["root"])[1]
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

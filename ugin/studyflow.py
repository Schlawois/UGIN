"""Bind checked research observations to independent USD dataset permission.

Reference observations become known training material only after approval.
They must never be advertised as unseen final tests after that transition.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

from .common import atomic_write, canonical, digest, rpc
from .modeldata import prompt
from .researchlab import (
    encoded,
    private_location,
    read_json,
    validate_proposal,
    validate_suite,
)
from .training_policy import validate_training_rows


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    atomic_write(path, canonical(value))


def prepare(root, research_root, proposal_id, reference, context=256):
    if not isinstance(proposal_id, str) or not re.fullmatch(
        r"[0-9a-f]{32}", proposal_id
    ):
        raise ValueError("Research proposal ID required")
    if type(context) is not int or not 128 <= context <= 1048576:
        raise ValueError("Explicit model context required")
    proposal_path = private_location(research_root) / proposal_id / "proposal.json"
    record, proposal_sha = read_json(proposal_path, 24000)
    proposal = validate_proposal(record["proposal"])
    suite, suite_sha = read_json(private_location(reference), 60000)
    validate_suite(suite)
    proof = None
    for path in sorted(proposal_path.parent.glob("review-*/report.json")):
        value, _ = read_json(path, 12000)
        if (
            value.get("proposal_sha256") == proposal_sha
            and value.get("reference_sha256") == suite_sha
            and value.get("status") == "supported_on_reference"
            and value.get("solver_correct") == len(suite["cases"])
            and value.get("verifier_false_positive") == 0
            and value.get("verifier_false_negative") == 0
        ):
            proof = value
            break
    if proof is None:
        raise ValueError("A supported exact-reference research review is required")
    examples = []
    for case in suite["cases"]:
        row = {
            "domain": proposal["field"][:80],
            "question": proposal["field"][:80]
            + " | Eingabe: "
            + encoded(case["input"]).decode(),
            "answer": encoded(case["expected"]).decode(),
            "family": "research:" + suite_sha + ":" + case["family"],
            "provenance": "Checked research "
            + proposal_id
            + "; reference-sha256:"
            + suite_sha,
        }
        if (
            len(prompt(row["question"], row["domain"]).encode())
            + len(row["answer"].encode())
            + 1
            > context
        ):
            raise ValueError("Research observations require a larger model context")
        examples.append(row)
    # Existing independent policy requires train AND validation family coverage.
    # Never split one reference family artificially just to force acceptance.
    validate_training_rows(examples)
    params = {"title": ("Forschung: " + proposal["field"])[:120], "examples": examples}
    if len(canonical(examples)) > 24000:
        raise ValueError("Research dataset exceeds USD payload budget")
    root = private_location(root)
    root.mkdir(parents=True, exist_ok=False)
    snapshots = {
        "proposal.json": record,
        "reference.json": suite,
        "review.json": proof,
        "request.json": {"action": "dataset.approve", "params": params},
    }
    for name, value in snapshots.items():
        atomic_write(root / name, canonical(value), mode=0o400)
    profile = {
        "schema": 1,
        "proposal_id": proposal_id,
        "snapshots": {name: sha(root / name) for name in snapshots},
        "examples_digest": digest(examples),
    }
    write(root / "profile.json", profile)
    state = {
        "schema": 1,
        "status": "prepared",
        "profile_sha256": sha(root / "profile.json"),
        "training_started": False,
    }
    write(root / "state.json", state)
    return state


def inspect(root):
    root = private_location(root)
    state, _ = read_json(root / "state.json", 20000)
    profile, fingerprint = read_json(root / "profile.json", 12000)
    if (
        state.get("schema") != 1
        or profile.get("schema") != 1
        or fingerprint != state["profile_sha256"]
    ):
        raise ValueError("Research dataset flow profile changed")
    if set(profile["snapshots"]) != {
        "proposal.json",
        "reference.json",
        "review.json",
        "request.json",
    }:
        raise ValueError("Unexpected research dataset snapshot")
    for name, expected in profile["snapshots"].items():
        path = root / name
        if path.is_symlink() or sha(path) != expected:
            raise ValueError("Research dataset flow input changed")
    return root, state, profile


def verify_dataset(root, state, profile, dataset):
    request = json.loads((root / "request.json").read_text())
    if (
        dataset.get("id") != state["request"]
        or dataset.get("status") != "active"
        or dataset["examples"] != request["params"]["examples"]
        or dataset["title"] != request["params"]["title"]
        or dataset["approval"]["request"] != state["request"]
        or dataset["approval"]["status"] != "admin_approved"
        or dataset["approval"]["digest"] != profile["examples_digest"]
        or digest(dataset["examples"]) != profile["examples_digest"]
    ):
        raise ValueError("USD dataset differs from the exact approved observations")
    validate_training_rows(dataset["examples"])
    return dataset


def verified_dataset(root, state, profile, socket, transport):
    dataset = transport(socket, "datasets.get", {"id": state["request"]})
    return verify_dataset(root, state, profile, dataset)


def advance(root, socket, transport=rpc):
    root = private_location(root)
    from .flowlock import acquire

    lock = acquire(root / "advance.lease")
    try:
        root, state, profile = inspect(root)
        if (
            not isinstance(socket, str)
            or not socket
            or state.get("socket", socket) != socket
        ):
            raise ValueError("Fixed USD endpoint required")
        state["socket"] = socket
        if state["status"] in ("rejected", "needs_inspection"):
            return state
        if state["status"] == "request_inflight":
            state.update(
                status="needs_inspection",
                reason="Lost mutating RPC result; no duplicate request",
            )
            write(root / "state.json", state)
            return state
        if state["status"] == "prepared":
            state["status"] = "request_inflight"
            write(root / "state.json", state)
            response = transport(
                socket, "request", json.loads((root / "request.json").read_text())
            )
            identifier = response.get("request")
            if not isinstance(identifier, str) or not re.fullmatch(
                r"[0-9a-f]{32}", identifier
            ):
                raise ValueError("Invalid USD dataset request identity")
            state.update(status="awaiting_approval", request=identifier)
        elif state["status"] == "approved":
            verified_dataset(root, state, profile, socket, transport)
        else:
            response = transport(
                socket, "request.status", {"request": state["request"]}
            )
            status = response["status"]
            if status in ("abgelehnt", "abgelehnt_timeout"):
                state["status"] = "rejected"
            elif status in ("pending", "challenged"):
                state["status"] = "awaiting_approval"
            elif status == "ausgeführt":
                dataset = verified_dataset(root, state, profile, socket, transport)
                write(root / "approved.json", dataset)
                state.update(
                    status="approved", approved_sha256=sha(root / "approved.json")
                )
            else:
                state.update(
                    status="needs_inspection",
                    reason="Unexpected USD outcome: " + str(status),
                )
        write(root / "state.json", state)
        return state
    finally:
        lock.close()


def approved_rows(root, socket, transport=rpc, *, active=None):
    root, state, profile = inspect(root)
    if state["status"] != "approved":
        return []
    if sha(root / "approved.json") != state["approved_sha256"]:
        raise ValueError("Accepted research dataset snapshot changed")
    if active is None:
        dataset = verified_dataset(root, state, profile, socket, transport)
    else:
        current = active.get(state["request"])
        if (
            not current
            or current["status"] != "active"
            or current["digest"] != profile["examples_digest"]
        ):
            from .common import Denied

            raise Denied("Research dataset permission revoked or changed")
        dataset = verify_dataset(
            root, state, profile, json.loads((root / "approved.json").read_text())
        )
    return [
        dict(row, license="Owner-approved research observations")
        for row in dataset["examples"]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    for name in ("root", "research-root", "proposal-id", "reference"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--context", type=int, default=256)
    for name in ("advance", "rows"):
        p = sub.add_parser(name)
        p.add_argument("--root", required=True)
        p.add_argument("--socket", required=True)
    args = vars(parser.parse_args())
    operation = args.pop("command")
    if operation == "prepare":
        result = prepare(**args)
    elif operation == "advance":
        result = advance(**args)
    else:
        result = approved_rows(**args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

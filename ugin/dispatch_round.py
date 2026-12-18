"""Persist one owner-prepared training handoff through USD, without self-approval.

Each invocation advances once. A lost request reply requires inspection instead
of silently creating another request. Worker results remain quarantined.
"""

import argparse
import json
from pathlib import Path

from .common import atomic_write, canonical, rpc
from .dispatch_service import stage


def prepare(
    root,
    config_root,
    data,
    model_config,
    worker,
    steps,
    initializer=None,
    *,
    batch=2,
    accumulate=1,
    training_settings=None,
):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    params = stage(
        config_root,
        data,
        model_config,
        worker,
        steps,
        initializer,
        batch=batch,
        accumulate=accumulate,
        training_settings=training_settings,
    )
    state = {"schema": 1, "status": "prepared", "params": params}
    atomic_write(root / "state.json", canonical(state))
    return state


def advance(root, socket, transport=rpc):
    root = Path(root)
    from .flowlock import acquire

    lock = acquire(root / "advance.lease")
    try:
        path = root / "state.json"
        state = json.loads(path.read_text())
        if state["schema"] != 1:
            raise ValueError("Unknown dispatch round schema")
        if state["status"] == "request_inflight":
            raise RuntimeError("Request outcome uncertain; owner inspection required")
        if state["status"] in ("rejected", "needs_inspection", "quarantined"):
            return state
        if state["status"] == "prepared":
            state["status"] = "request_inflight"
            atomic_write(path, canonical(state))
            response = transport(
                socket,
                "request",
                {"action": "training.dispatch", "params": state["params"]},
            )
            state.update(request=response["request"], status="awaiting_approval")
        else:
            response = transport(
                socket, "request.status", {"request": state["request"]}
            )
            state["usd_status"] = response["status"]
            if response["status"] in ("pending", "challenged", "executing"):
                state["status"] = "awaiting_approval"
            elif response["status"] in ("abgelehnt", "abgelehnt_timeout"):
                state["status"] = "rejected"
            elif response["status"] == "ausgeführt" and "dispatch" in response:
                receipt = response["dispatch"]
                state["dispatch"] = receipt
                state["status"] = {
                    "queued": "queued",
                    "leased": "running",
                    "completed": "quarantined",
                }.get(receipt["state"], "needs_inspection")
            else:
                state["status"] = "needs_inspection"
        atomic_write(path, canonical(state))
        return state
    finally:
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    for name in ("root", "config-root", "data", "model-config", "worker"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--initializer")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accumulate", type=int, default=1)
    p.add_argument(
        "--training-settings", help="JSON file with all five training settings"
    )
    p = sub.add_parser("advance")
    p.add_argument("--root", required=True)
    p.add_argument("--socket", required=True)
    args = vars(parser.parse_args())
    action = args.pop("command")
    if action == "prepare" and args["training_settings"] is not None:
        args["training_settings"] = json.loads(
            Path(args["training_settings"]).read_text()
        )
    result = prepare(**args) if action == "prepare" else advance(**args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Read workflow status or perform one bounded owner-requested workflow tick."""

import argparse
import json
import sys
from pathlib import Path

from .learningflows import profile_at
from .learningplan import bounded_task, plan_at, workflow_sockets
from .trainservice import read


def status(home):
    """Inspect frozen configuration and saved results without advancing any flow."""
    home = Path(home).resolve()
    plan = plan_at(home)
    profile = profile_at(home, plan)
    result = {
        "home": str(home),
        "enabled": profile is not None,
        "requested": read(home / "request.json")["desired"],
        "learning_phase": read(home / "state.json")["phase"],
        "workflow_sha256": plan.get("workflow_sha256"),
        "profile": profile,
        "last_tick": None,
        "status_source": "local_saved_state_not_live_usd",
    }
    saved = home / "workflow-status.json"
    if saved.exists():
        result["last_tick"] = read(saved)
    return result


def tick(home, seconds=120):
    """Advance bounded work, preserving the owner's learning run/stop request."""
    if sys.platform != "linux":
        raise RuntimeError("The resource-controlled workflow tick requires Linux")
    if type(seconds) is not int or not 1 <= seconds <= 300:
        raise ValueError("Workflow tick budget must be 1..300 seconds")
    import fcntl

    home = Path(home).resolve()
    result = status(home)
    if not result["enabled"]:
        return result
    with (home / "learning.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError(
                "Learning supervisor or another workflow tick is active; stop it and wait for exit first"
            ) from None
        # Explicit tick permission is separate from permission to run the learner.
        # No command() or write to request.json belongs in this operator helper.
        bounded_task(
            "workflows", ["--home", home], home / "workflows.log", seconds=seconds,
            sandbox_ro=workflow_sockets(home, plan_at(home)),
        )
    return status(home)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("status", "tick"):
        item = sub.add_parser(name)
        item.add_argument("--home", required=True)
        if name == "tick":
            item.add_argument("--seconds", type=int, default=120)
    args = vars(parser.parse_args())
    operation = args.pop("command")
    print(json.dumps((status if operation == "status" else tick)(**args), indent=2))


if __name__ == "__main__":
    main()

"""Hand newly generated curriculum rounds to USD and independently review returns.

This module grants no permission and never activates a main model. A result
which fails the fixed performance gate stays in its laboratory directory.
"""

import time
import uuid
from pathlib import Path

from .common import rpc
from .cycle_dispatch import DistributedTraining
from .learningflows import profile_at
from .trainservice import digest, plan_at, read, write
from .trainsettings import DEFAULTS, checkpoint_settings


def _eligible(report):
    return report.get("passed") is True


def confirmed_effect(desired, response, staging=False):
    """True only when the USD reply proves the requested effect took place."""
    if not isinstance(response, dict):
        return False
    status, state = response.get("status"), response.get("state")
    if staging:
        return desired == "stop" and status in ("aborted", "missing")
    if desired == "stop":
        if status == "abgelehnt":
            return True
        if state == "never_published":
            return True
        return status == "controlled" and state in ("cancelled", "completed", "failed")
    return (
        status == "controlled"
        and response.get("desired") == desired
        and state in ("prepared", "queued", "leased")
    )


def control_attempt(attempt, desired, socket, transport):
    """Send owner control; returns the stored marker (or None without dispatch).

    Uncertain replies (awaiting commit, unknown after crash, inspection) stay
    unconfirmed and are retried for this same request only. They never resume
    or create work.
    """
    path = attempt / "dispatch" / "state.json"
    if not path.exists():
        return None
    handoff = read(path)
    marker = attempt / "owner-control.json"
    previous = read(marker) if marker.exists() else None
    if (
        previous
        and previous.get("desired") == desired
        and previous.get("confirmed") is True
    ):
        return previous
    if "request" not in handoff:
        if desired == "stop" and handoff["status"] in ("staging", "prepared"):
            write(marker, {"desired": "stop", "confirmed": False})
            response = transport(
                socket, "training.stage.abort", {"job": handoff["params"]["job"]}
            )
            value = {
                "desired": "stop",
                "response": response,
                "confirmed": confirmed_effect("stop", response, staging=True),
            }
            write(marker, value)
            return value
        return previous
    # Initial run is already the explicit dispatch permission; only changes
    # require a control RPC. Retrying a lost reply targets this same job only.
    if desired == "run" and previous is None:
        return None
    write(
        marker, {"request": handoff["request"], "desired": desired, "confirmed": False}
    )
    response = transport(
        socket, "training.control", {"request": handoff["request"], "desired": desired}
    )
    value = {
        "request": handoff["request"],
        "desired": desired,
        "response": response,
        "confirmed": confirmed_effect(desired, response),
    }
    if not value["confirmed"] and response.get("status") in (
        "requires_inspection",
        "unbekannt_nach_abbruch",
    ):
        value["requires_inspection"] = True
    write(marker, value)
    return value


def review_candidate(home, folder, checkpoint, initializer, expected, deadline):
    from .learningplan import bounded_task
    from .learningplan import plan_at as learning_plan
    from .resourceguard import hardware

    marker = folder / "worker-review.json"
    binding = {
        "candidate_sha256": digest(checkpoint),
        "initializer_sha256": digest(initializer),
        "settings": expected,
    }
    if marker.exists():
        previous = read(marker)
        if previous["binding"] != binding:
            raise ValueError("Independently reviewed worker candidate changed")
        path = home / previous["assessment"]
        if (
            not path.resolve().is_relative_to(folder)
            or digest(path) != previous["sha256"]
        ):
            raise ValueError("Independent worker assessment changed")
        return read(path), path
    owner_plan = learning_plan(home)
    profile = profile_at(home, owner_plan)
    registry = folder / "worker-registry"
    settings = folder / "worker-expected-settings.json"
    write(settings, expected)
    remaining = max(1, int(deadline - time.monotonic()))
    matches = sorted((registry / "reviews").glob("*/assessment.json"))
    if not matches:
        bounded_task(
            "model-assess",
            [
                "--registry",
                registry,
                "assess",
                "--candidate",
                checkpoint,
                "--training-data",
                folder / "data.sqlite",
                "--audit-data",
                home / "workflow" / profile["distributed"]["audit"],
                "--reference-baseline",
                initializer,
                "--initializer-bundle",
                initializer,
                "--expected-config",
                home / "config.json",
                "--expected-steps",
                plan_at(folder / "training")["steps"],
                "--expected-settings",
                settings,
                "--seconds",
                min(120, remaining),
                "--memory-mib",
                max(512, int(hardware()["ram_bytes"] * 0.4 / 1024**2)),
            ],
            folder / "worker-review.log",
            seconds=remaining,
            control_home=home,
        )
    matches = sorted((registry / "reviews").glob("*/assessment.json"))
    if len(matches) != 1:
        raise ValueError("Expected exactly one independent worker assessment")
    path = matches[0]
    report = read(path)
    if (
        report["candidate_sha256"] != binding["candidate_sha256"]
        or report["initializer_sha256"] != binding["initializer_sha256"]
        or report["settings"] != expected
        or report["training_sha256"] != digest(folder / "data.sqlite")
        or report["audit_sha256"]
        != digest(home / "workflow" / profile["distributed"]["audit"])
        or digest(path.parent / "model.npz") != report["bundle_sha256"]
    ):
        raise ValueError("Independent review candidate mismatch")
    write(
        marker,
        {
            "binding": binding,
            "assessment": str(path.relative_to(home)),
            "sha256": digest(path),
        },
    )
    return report, path


def run_round(home, folder, plan, metadata, deadline, transport=rpc):
    from .learningplan import bounded_task

    home, folder = Path(home).resolve(), Path(folder).resolve()
    profile = profile_at(home, plan)
    worker = profile["distributed"]
    training = folder / "training"
    training_plan = plan_at(training)
    initializer = training / "initialize.npz"
    if not training_plan.get("initialize_sha256"):
        initializer = folder / "dispatch-initial.npz"
        if not initializer.exists():
            bounded_task(
                "initialize",
                ["--config", home / "config.json", "--output", initializer],
                folder / "dispatch-initialize.log",
                seconds=max(1, int(deadline - time.monotonic())),
                control_home=home,
            )
    expected = checkpoint_settings(
        DEFAULTS
        | {
            "lr": training_plan.get("lr", DEFAULTS["lr"]),
            "focus_domain": training_plan.get("focus_domain"),
        },
        training_plan["batch"],
        1,
    )
    pointer = training / "remote-attempt.json"
    name = read(pointer)["name"] if pointer.exists() else "remote"
    if Path(name).name != name or not name.startswith("remote"):
        raise ValueError("Invalid remote training attempt")
    attempt = training / "attempts" / name
    marker = attempt / "owner-control.json"
    if marker.exists() and read(marker)["desired"] == "stop":
        # Starting again after an explicit cancellation requires a fresh USD
        # approval. Old checkpoints/receipts remain available for inspection.
        # An unconfirmed stop must never lead to an additional dispatch.
        stopped = control_attempt(attempt, "stop", profile["usd_socket"], transport)
        if stopped is not None and stopped.get("confirmed") is not True:
            raise ValueError(
                "Previous remote stop is unconfirmed; inspect the USD queue first"
            )
        name = "remote-" + uuid.uuid4().hex
        attempt = training / "attempts" / name
    write(pointer, {"name": name})
    attempt.mkdir(exist_ok=True)
    args = ["ugin.modeltrain", "train"]
    options = {
        "config": training / "config.json",
        "data": training / "data.sqlite",
        "output": attempt,
        "steps": training_plan["steps"],
        "initialize-bundle": initializer,
        **{key.replace("_", "-"): value for key, value in expected.items()},
    }
    for name, value in options.items():
        args += ["--" + name, str(value)]
    bridge = DistributedTraining(
        worker["config_root"],
        worker["queue_home"],
        worker["worker"],
        profile["usd_socket"],
        transport,
        remote=True,
    )
    stop_marker = folder / "dispatch-stop"
    while True:
        desired = read(home / "request.json")["desired"]
        if desired == "stop" or time.monotonic() >= deadline:
            control_attempt(attempt, "stop", profile["usd_socket"], transport)
            return {"state": "stopped", "checkpoint": None, "review": None}
        if desired == "pause":
            control_attempt(attempt, "pause", profile["usd_socket"], transport)
            state = read(home / "state.json")
            state["phase"] = "paused"
            write(home / "state.json", state)
            time.sleep(0.2)
            continue
        if desired != "run":
            raise ValueError("Invalid owner learning command")
        control_attempt(attempt, "run", profile["usd_socket"], transport)
        state = read(home / "state.json")
        state["phase"] = "awaiting_dispatch"
        write(home / "state.json", state)
        if bridge(args, attempt, stop_marker):
            break
        time.sleep(min(2.1, max(0, deadline - time.monotonic())))
    checkpoint = attempt / f"step-{training_plan['steps']:09d}.pt"
    report, path = review_candidate(
        home, folder, checkpoint, initializer, expected, deadline
    )
    result = {
        "state": "completed" if _eligible(report) else "awaiting_owner",
        "checkpoint": checkpoint,
        "review": str(path.relative_to(home)),
    }
    write(
        training / "state.json",
        {
            **result,
            "checkpoint": str(checkpoint),
            "step": training_plan["steps"],
            "main_model_activated": False,
        },
    )
    return result

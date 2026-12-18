"""Resumable, controlled learning-rate trials from identical model weights.

Validation chooses a strategy; independent final model acceptance remains separate.
All training and reviews use the fixed resource-controlled service boundary.
The winner is the largest validation NLL gain: exact answers after a few
dozen updates are seed noise (measured 2026-11: they ranked the rates
opposite to full rounds, while the NLL gain ranked them like full rounds).
"""

import argparse
import json
import math
import shutil
import time
import uuid
from pathlib import Path

from .trainservice import check_procedure, digest, initialize_directory, latest
from .trainservice import command as train_command
from .trainservice import initialize as init_training
from .trainservice import run as run_training

MAX_PILOT_STEPS = 200


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    from .common import atomic_write, canonical

    atomic_write(path, canonical(value))


def initialize(
    home,
    config,
    data,
    initializer=None,
    rates=(0.0001, 0.001),
    steps=2,
    device="cpu",
    focus_domain=None,
    warmup=None,
    seed=None,
):
    if type(steps) is not int or not 1 <= steps <= MAX_PILOT_STEPS:
        raise ValueError(
            f"Controlled pilot budget must be 1..{MAX_PILOT_STEPS} updates per strategy"
        )
    if (
        not 2 <= len(rates) <= 4
        or len(set(rates)) != len(rates)
        or any(
            type(rate) not in (float, int)
            or not math.isfinite(rate)
            or not 0 < rate <= 0.01
            for rate in rates
        )
    ):
        raise ValueError("Provide two to four distinct bounded learning rates")
    if device not in ("cpu", "cuda"):
        raise ValueError("Explicit cpu/cuda device required")
    home = Path(home).resolve()
    home.mkdir(parents=True, exist_ok=False)
    for source, name in ((config, "config.json"), (data, "data.sqlite")):
        shutil.copyfile(source, home / name)
    if initializer:
        shutil.copyfile(initializer, home / "initial.npz")
    plan = {
        "schema": 1,
        "steps": steps,
        "rates": list(rates),
        "device": device,
        "focus_domain": focus_domain,
        "config_sha256": digest(home / "config.json"),
        "data_sha256": digest(home / "data.sqlite"),
        "provided_initial_sha256": digest(home / "initial.npz")
        if initializer
        else None,
    }
    # Pilots inside the trainer's default warmup of 100 updates barely move
    # the weights; learning-plan schema 2 runs them with warmup 0.
    procedure = {k: v for k, v in (("warmup", warmup), ("seed", seed)) if v is not None}
    if procedure:
        plan["procedure"] = check_procedure(procedure)
    write(home / "plan.json", plan)
    (home / "plan.sha256").write_text(digest(home / "plan.json") + "\n")
    write(home / "state.json", {"phase": "ready", "trials": [], "active": None})
    write(home / "request.json", {"desired": "stop"})
    return plan


def plan_at(home):
    plan = read(home / "plan.json")
    if digest(home / "plan.json") != (home / "plan.sha256").read_text().strip():
        raise ValueError("Meta-experiment plan changed")
    for name, suffix in (("config", ".json"), ("data", ".sqlite")):
        if digest(home / (name + suffix)) != plan[name + "_sha256"]:
            raise ValueError("Meta-experiment input changed")
    if (
        plan["provided_initial_sha256"]
        and digest(home / "initial.npz") != plan["provided_initial_sha256"]
    ):
        raise ValueError("Meta-experiment initializer changed")
    return plan


def command(home, desired):
    home = Path(home).resolve()
    plan_at(home)
    if desired not in ("run", "pause", "stop"):
        raise ValueError("Unknown meta-experiment control command")
    write(home / "request.json", {"desired": desired})
    state = read(home / "state.json")
    if state.get("active"):
        path = (home / state["active"]).resolve()
        if not path.is_relative_to(home) or path == home:
            raise ValueError("Meta-experiment active path escaped its home")
        train_command(path, desired)


def run(home, max_seconds=600, control_home=None, notify=None):
    import fcntl

    from .learningplan import bounded_task

    if type(max_seconds) is not int or not 1 <= max_seconds <= 86400:
        raise ValueError("Invalid meta-experiment deadline")
    home = Path(home).resolve()
    plan = plan_at(home)
    control_home = Path(control_home).resolve() if control_home else home
    with (home / "experiment.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("Meta-experiment already running") from None
        state = read(home / "state.json")
        deadline = time.monotonic() + max_seconds

        def wait_permission():
            while True:
                desired = read(control_home / "request.json")["desired"]
                if desired == "stop" or time.monotonic() >= deadline:
                    raise InterruptedError(
                        "Meta-experiment stopped or budget exhausted"
                    )
                if desired == "run":
                    return
                if desired != "pause":
                    raise ValueError("Invalid meta-experiment control")
                state["phase"] = "paused"
                write(home / "state.json", state)
                time.sleep(0.2)

        try:
            wait_permission()
            if not (home / "initial.npz").is_file():
                temporary = home / ("initial-" + uuid.uuid4().hex + ".npz")
                bounded_task(
                    "initialize",
                    ["--config", home / "config.json", "--output", temporary],
                    home / "initial.log",
                    seconds=max(1, int(deadline - time.monotonic())),
                    control_home=control_home,
                )
                temporary.replace(home / "initial.npz")
            initial_sha = digest(home / "initial.npz")
            if state.get("initial_sha256", initial_sha) != initial_sha:
                raise ValueError("Controlled initial weights changed")
            state["initial_sha256"] = initial_sha
            write(home / "state.json", state)
            for row in state["trials"]:
                path = (home / row["report"]).resolve()
                if (
                    not path.is_relative_to(home)
                    or digest(path) != row["report_sha256"]
                ):
                    raise ValueError("Completed strategy review changed")
            for index, rate in enumerate(plan["rates"]):
                if index < len(state["trials"]):
                    continue
                wait_permission()
                folder = home / ("trial-" + str(index))
                if not (folder / "plan.sha256").is_file():
                    initialize_directory(
                        init_training,
                        folder,
                        home / "config.json",
                        home / "data.sqlite",
                        steps=plan["steps"],
                        batch=2,
                        eval_every=plan["steps"],
                        device=plan["device"],
                        initializer=home / "initial.npz",
                        lr=rate,
                        focus_domain=plan["focus_domain"],
                        procedure=plan.get("procedure"),
                    )
                state.update(active=str(folder.relative_to(home)), phase="training")
                write(home / "state.json", state)
                if notify:
                    notify(folder)
                train_command(folder, read(control_home / "request.json")["desired"])
                result = run_training(
                    folder, max_seconds=max(1, int(deadline - time.monotonic()))
                )
                if result["state"] != "completed":
                    state["phase"] = result["state"]
                    write(home / "state.json", state)
                    return state
                wait_permission()
                checkpoint = latest(folder)[1]
                review_dir = folder / ("review-" + uuid.uuid4().hex)
                review_dir.mkdir()
                report_path = review_dir / "report.json"
                state["phase"] = "reviewing"
                write(home / "state.json", state)
                bounded_task(
                    "lesson-review",
                    [
                        "--checkpoint",
                        checkpoint,
                        "--data",
                        home / "data.sqlite",
                        "--baseline",
                        home / "initial.npz",
                        "--output",
                        report_path,
                        "--device",
                        plan["device"],
                        "--nll-only",  # only the NLL gain, domain NLL and exact are read
                    ],
                    review_dir / "review.log",
                    seconds=max(1, int(deadline - time.monotonic())),
                    control_home=control_home,
                )
                report = read(report_path)
                if digest(home / "initial.npz") != initial_sha:
                    raise ValueError(
                        "Controlled initial weights changed during comparison"
                    )
                candidate, baseline = report["candidate"], report["baseline"]
                safe = all(
                    candidate["domains"][domain]["nll"] <= values["nll"] * 1.02
                    for domain, values in baseline["domains"].items()
                )
                state["trials"].append(
                    {
                        "lr": rate,
                        "steps": plan["steps"],
                        "seed": plan.get("procedure", {}).get("seed", 271),
                        "initial_sha256": initial_sha,
                        "data_sha256": plan["data_sha256"],
                        "report": str(report_path.relative_to(home)),
                        "report_sha256": digest(report_path),
                        "nll_gain": report["nll_gain"],
                        "exact": candidate["exact"],
                        "eligible": safe and report["nll_gain"] > 1e-6,
                    }
                )
                state["active"] = None
                write(home / "state.json", state)
            eligible = [row for row in state["trials"] if row["eligible"]]
            winner = (
                max(eligible, key=lambda row: row["nll_gain"])
                if eligible
                else None
            )
            state.update(
                phase="completed",
                active=None,
                selected_lr=winner["lr"] if winner else None,
                scope="Controlled short validation comparison; pilot weights are discarded; not final acceptance or universal strategy superiority",
            )
            state.pop("error", None)
            write(home / "state.json", state)
            return state
        except InterruptedError as exc:
            state["phase"] = "stopped"
            state["stop_reason"] = str(exc)[:600]
            write(home / "state.json", state)
            return state
        except Exception as exc:
            state.update(phase="error", error=str(exc))
            write(home / "state.json", state)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init")
    p.add_argument("--home", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--initializer")
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for name in ("run", "resume", "pause", "stop", "status"):
        p = sub.add_parser(name)
        p.add_argument("--home", required=True)
        if name == "run":
            p.add_argument("--max-seconds", type=int, default=600)
    args = vars(parser.parse_args())
    operation = args.pop("command")
    home = Path(args["home"]).resolve()
    if operation == "init":
        result = initialize(**args)
    elif operation == "run":
        result = run(**args)
    elif operation == "status":
        result = read(home / "state.json")
    else:
        command(home, {"resume": "run", "pause": "pause", "stop": "stop"}[operation])
        result = {"requested": operation}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

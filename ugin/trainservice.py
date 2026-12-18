"""Independent local Linux training supervisor, with bounded owner-started runs."""

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from .common import atomic_write, canonical
from .resourceguard import (
    SOFT_MEMORY_FRACTION,
    THERMAL_PAUSE_C,
    THERMAL_RESUME_C,
    CPUQuota,
    ScopeMemory,
    estimate_training_bytes,
    gpu_status,
    hardware,
    memory_exit,
    process_tree_usage,
    process_usage,
    smaller_microbatch,
)
from .traincontrol import replace_write

# Decision 14: a memory exit is no failure. The trainer continues from its
# newest checkpoint after this backoff (doubling, capped), first with the same
# settings, then with smaller micro-batches. Time checkpoints bound the loss.
MEMORY_BACKOFF_SECONDS = (10, 300)
CHECKPOINT_SECONDS = 300


def write(path, value, durable=True):
    (atomic_write if durable else replace_write)(path, canonical(value))


def read(path):
    return json.loads(Path(path).read_text())


def holds(path, data):
    """Whether path is a regular file with exactly these bytes, read without
    following a link or blocking on a FIFO (the trainer can write its home)."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        return stat.S_ISREG(os.fstat(fd).st_mode) and os.read(fd, len(data) + 1) == data
    finally:
        os.close(fd)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# Optional training procedure of a plan (learning-plan schema 2): passed to the
# trainer as flags; a plan without it keeps the trainer defaults.
PROCEDURE = {
    "warmup": range(0, 100001),
    "seed": range(0, 2**31),
    "schedule": ("constant", "cosine"),
    "sampler": ("random", "epoch"),
    "eval_limit": range(1, 513),
    "eval_exact": (True, False),
    "train_eval": (True, False),
}


def check_procedure(procedure):
    if not isinstance(procedure, dict) or any(
        name not in PROCEDURE
        or type(value) is not type(next(iter(PROCEDURE[name])))
        or value not in PROCEDURE[name]
        for name, value in procedure.items()
    ):
        raise ValueError("Invalid training procedure")
    return dict(procedure)


def initialize_directory(factory, home, *args, complete_marker="plan.sha256", **kwargs):
    """Commit an internally prepared job directory only after initialization.

    Incomplete historical attempts are retained for diagnosis. A complete plan
    is never replaced by retrying initialization.
    """
    home = Path(home)
    if home.exists():
        if (home / complete_marker).is_file():
            raise FileExistsError(home)
        home.rename(home.with_name(home.name + ".incomplete-" + uuid.uuid4().hex))
    temporary = home.with_name(home.name + ".creating-" + uuid.uuid4().hex)
    result = factory(temporary, *args, **kwargs)
    temporary.rename(home)
    return result


def initialize(
    home,
    config,
    data,
    steps=1000,
    batch=2,
    device="cpu",
    eval_every=20,
    initializer=None,
    lr=0.0003,
    focus_domain=None,
    procedure=None,
):
    if sys.platform != "linux":
        raise RuntimeError("The resource-controlled training service requires Linux")
    if procedure is not None:
        procedure = check_procedure(procedure)
    if any(
        type(v) is not int or not 1 <= v <= maximum
        for v, maximum in ((steps, 10000000), (batch, 64), (eval_every, 100))
    ):
        raise ValueError("Invalid owner training budget")
    if device not in ("cpu", "cuda"):
        raise ValueError("Explicit cpu/cuda device required")
    if focus_domain is not None and (
        not isinstance(focus_domain, str) or not 1 <= len(focus_domain) <= 100
    ):
        raise ValueError("Invalid focus domain")
    if type(lr) not in (int, float) or not math.isfinite(lr) or not 0 < lr <= 0.01:
        raise ValueError("Invalid owner learning-rate budget")
    # ModelConfig is imported only for initialization, not by the running monitor.
    from .modeldata import Dataset
    from .modeltypes import configuration

    cfg = configuration(read(config))
    cfg.validate()
    host = hardware()
    estimate = cfg.parameters() * 20 + batch * cfg.context * cfg.width * cfg.layers * 24
    if estimate > host["ram_bytes"] * 0.4:
        raise ValueError("Estimated training footprint exceeds the service RAM budget")
    for split in ("train", "validation", "sealed"):
        ds = Dataset(data, split, cfg.context)
        if (
            split == "train"
            and focus_domain
            and not ds.db.execute(
                "SELECT count(*) FROM samples WHERE split='train' AND domain=?",
                (focus_domain,),
            ).fetchone()[0]
        ):
            ds.close()
            raise ValueError("Focus domain is absent from the training split")
        ds.close()
    home = Path(home).resolve()
    home.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config, home / "config.json")
    shutil.copyfile(data, home / "data.sqlite")
    initializer_sha = None
    if initializer:
        from .modelbundle import inspect_bundle

        metadata, _ = inspect_bundle(initializer, cfg.parameters())
        if configuration(metadata["config"]) != cfg:
            raise ValueError("Initializer architecture mismatch")
        shutil.copyfile(initializer, home / "initialize.npz")
        initializer_sha = digest(home / "initialize.npz")
    plan = {
        "schema": 1,
        "steps": steps,
        "batch": batch,
        "device": device,
        "eval_every": eval_every,
        "config_sha256": digest(home / "config.json"),
        "data_sha256": digest(home / "data.sqlite"),
        "initialize_sha256": initializer_sha,
        "lr": lr,
        "focus_domain": focus_domain,
    }
    if procedure:
        plan["procedure"] = procedure
    write(home / "plan.json", plan)
    (home / "plan.sha256").write_text(digest(home / "plan.json") + "\n")
    (home / "attempts").mkdir()
    write(home / "request.json", {"desired": "stop"})
    write(home / "control.json", {"desired": "stop"})
    write(home / "state.json", {"state": "ready", "step": 0})
    return plan


def plan_at(home):
    if digest(home / "plan.json") != (home / "plan.sha256").read_text().strip():
        raise ValueError("Training plan changed")
    plan = read(home / "plan.json")
    for name in ("config", "data"):
        suffix = ".json" if name == "config" else ".sqlite"
        if digest(home / (name + suffix)) != plan[name + "_sha256"]:
            raise ValueError("Training input changed")
    if (
        plan.get("initialize_sha256")
        and digest(home / "initialize.npz") != plan["initialize_sha256"]
    ):
        raise ValueError("Training initializer changed")
    return plan


def command(home, desired):
    home = Path(home).resolve()
    plan_at(home)
    if desired not in ("run", "pause", "stop"):
        raise ValueError("Unknown service command")
    write(home / "request.json", {"desired": desired, "at": time.time()})


def best(home):
    """(checkpoint, metrics record) with the most exact answers (validation
    plus, where measured, recall of the taught facts: what the review
    counts), lower validation NLL breaking ties, then the later step;
    (None, None) without an exactly evaluated checkpoint."""
    found = []
    for path in (home / "attempts").glob("*/metrics.jsonl"):
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue  # a torn last line of an interrupted attempt
            values = record.get("validation") or {}
            recall = (record.get("recall") or {}).get("exact")
            checkpoint = path.parent / str(record.get("checkpoint"))
            if (
                type(values.get("exact")) is int
                and checkpoint.is_file()
                and not checkpoint.is_symlink()
                and math.isfinite(values.get("nll", math.nan))
            ):
                solved = values["exact"] + (recall if type(recall) is int else 0)
                found.append(((solved, -values["nll"], record["step"]), checkpoint, record))
    if not found:
        return None, None
    _, checkpoint, record = max(found, key=lambda item: item[0])
    return checkpoint, record


def latest(home):
    candidates = []
    for path in (home / "attempts").glob("*/step-*.pt"):
        match = re.fullmatch(r"step-([0-9]{9})\.pt", path.name)
        if match and path.is_file() and not path.is_symlink():
            candidates.append((int(match[1]), path.stat().st_mtime_ns, path))
    return max(candidates, default=(0, 0, None))[::2]


_WINDOWS_SENSOR = {"at": None, "value": None}


def _windows_temperature():
    """ACPI thermal zone via CIM (tenths of Kelvin); often needs admin rights.

    Cached for 30 s; no reading means no thermal pause, never a safe value.
    """
    now = time.monotonic()
    if _WINDOWS_SENSOR["at"] is not None and now - _WINDOWS_SENSOR["at"] < 30:
        return _WINDOWS_SENSOR["value"]
    _WINDOWS_SENSOR["at"] = now
    try:
        output = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Get-CimInstance -Namespace root/wmi -ClassName "
                "MSAcpi_ThermalZoneTemperature | "
                "Select-Object -ExpandProperty CurrentTemperature",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
        values = [int(v) / 10 - 273.15 for v in output.split() if v.isdigit()]
        values = [v for v in values if 0 < v < 150]
        _WINDOWS_SENSOR["value"] = max(values) if values else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        _WINDOWS_SENSOR["value"] = None
    return _WINDOWS_SENSOR["value"]


def cpu_temperature():
    if sys.platform == "win32":
        return _windows_temperature()
    values = []
    for root, pattern in (
        ("/sys/class/hwmon", "*/temp*_input"),
        ("/sys/class/thermal", "thermal_zone*/temp"),
    ):
        for path in Path(root).glob(pattern):
            try:
                value = float(path.read_text()) / 1000
                if 0 < value < 150:
                    values.append(value)
            except (OSError, ValueError):
                continue
    return max(values) if values else None


def run(home, max_seconds=86400, retries=3):
    if sys.platform != "linux":
        raise RuntimeError("The training supervisor currently requires Linux")
    import fcntl

    if (
        type(max_seconds) is not int
        or not 1 <= max_seconds <= 86400
        or type(retries) is not int
        or not 0 <= retries <= 10
    ):
        raise ValueError("Invalid supervisor budget")
    home = Path(home).resolve()
    plan = plan_at(home)
    lock = (home / "service.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        raise RuntimeError("Training supervisor is already running") from None
    stopped = False
    handlers = {}

    def stop(*_):
        nonlocal stopped
        stopped = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        handlers[sig] = signal.signal(sig, stop)
    deadline = time.monotonic() + max_seconds
    host = hardware()
    memory_limit = int(host["ram_bytes"] * 0.5) - max(
        64 * 1024**2, process_usage(os.getpid())["rss_bytes"] + 32 * 1024**2
    )
    from .modeltypes import configuration  # torch-free

    model_config = configuration(read(home / "config.json"))
    process = None
    try:
        # A child left by a killed supervisor receives PDEATHSIG. Do not overlap
        # a new allocator with it while it is completing its final checkpoint.
        old = read(home / "state.json")
        old_pid = old.get("child_pid")
        if old_pid and Path(f"/proc/{old_pid}").exists():
            raise RuntimeError(
                "Previous training child still exists; retry after it exits"
            )
        failures = 0
        deferrals, deferral, retry_at = 0, None, 0.0
        while True:
            step, checkpoint = latest(home)
            desired = read(home / "request.json")["desired"]
            if (
                desired == "stop"
                or stopped
                or time.monotonic() >= deadline
                or step >= plan["steps"]
            ):
                state = "completed" if step >= plan["steps"] else "stopped"
                write(
                    home / "state.json",
                    {
                        "state": state,
                        "step": step,
                        "checkpoint": str(checkpoint) if checkpoint else None,
                    },
                )
                return read(home / "state.json")
            if time.monotonic() < retry_at:
                write(
                    home / "state.json",
                    {
                        "state": "waiting_for_memory",
                        "step": step,
                        "checkpoint": str(checkpoint) if checkpoint else None,
                        "pid": os.getpid(),
                        "memory_deferrals": deferrals,
                        "reason": deferral,
                        "retry_in_seconds": round(retry_at - time.monotonic(), 1),
                    },
                )
                time.sleep(min(1.0, max(0.0, retry_at - time.monotonic())))
                continue
            microbatch = smaller_microbatch(plan["batch"], deferrals)
            attempt = home / "attempts" / uuid.uuid4().hex
            args = [
                sys.executable,
                "-m",
                "ugin.resourcechild",
                "--config",
                str(home / "config.json"),
                "--data",
                str(home / "data.sqlite"),
                "--output",
                str(attempt),
                "--steps",
                str(plan["steps"]),
                "--batch",
                str(plan["batch"]),
                "--accumulate",
                "1",
                "--device",
                plan["device"],
                "--eval-every",
                str(plan["eval_every"]),
                "--eval-limit",
                str(plan.get("procedure", {}).get("eval_limit", 32)),
                "--control-dir",
                str(home),
                "--checkpoint-seconds",
                str(CHECKPOINT_SECONDS),
            ]
            if microbatch:
                args += ["--microbatch", str(microbatch)]
            if checkpoint:
                args += ["--resume", str(checkpoint)]
            elif plan.get("initialize_sha256"):
                args += ["--initialize-bundle", str(home / "initialize.npz")]
            args += ["--lr", str(plan.get("lr", 0.0003))]
            if plan.get("focus_domain"):
                args += ["--focus-domain", plan["focus_domain"]]
            for name, value in plan.get("procedure", {}).items():
                flag = "--" + name.replace("_", "-")
                if name != "eval_limit" and value is not False:
                    args += [flag] if value is True else [flag, str(value)]
            write(home / "control.json", {"desired": desired})
            quota = CPUQuota(host["cpu_capacity"])
            thermal_pause = False
            gpu: dict[str, Any] = {"status": "not_measured"}
            next_sensor = 0.0
            frozen_until = None
            soft_since = None  # cooperative stop requested at the soft limit
            # The soft stop is a one-time early warning, never a standing
            # ceiling: right after a soft deferral only the hard limit stays
            # armed, so a run whose steady state sits just under it finishes.
            soft_armed = deferral != "memory_soft"
            memory_killed = stop_killed = False
            need = estimate_training_bytes(
                model_config, microbatch or plan["batch"], plan["device"]
            )
            with (home / "trainer.log").open("ab") as log:
                env = dict(
                    os.environ,
                    UGIN_RESOURCE_RAM_BYTES=str(memory_limit),
                    UGIN_RESOURCE_NEED_BYTES=str(need),
                    UGIN_SANDBOX_RW=str(home.resolve()),  # writes stay in this home
                    UGIN_DEATH_SIGNAL="KILL",  # also when frozen by the throttle
                )
                process = subprocess.Popen(
                    args,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                    env=env,
                )
                scope = ScopeMemory(process.pid)
                while process.poll() is None:
                    now = time.monotonic()
                    desired = read(home / "request.json")["desired"]
                    if desired not in ("run", "pause", "stop"):
                        raise ValueError("Invalid owner service command")
                    if stopped or now >= deadline:
                        desired = "stop"
                    if now >= next_sensor:
                        gpu = (
                            gpu_status()
                            if plan["device"] == "cuda"
                            else {"status": "not_used"}
                        )
                        temperatures = [
                            v["temperature_c"] for v in gpu.get("devices", [])
                        ]
                        cpu_temp = cpu_temperature()
                        if cpu_temp is not None:
                            temperatures.append(cpu_temp)
                        if temperatures and max(temperatures) >= THERMAL_PAUSE_C:
                            thermal_pause = True
                        elif temperatures and max(temperatures) <= THERMAL_RESUME_C:
                            thermal_pause = False
                        next_sensor = now + 3
                    if soft_since is not None:
                        desired = "stop"
                    effective = (
                        "pause" if thermal_pause and desired != "stop" else desired
                    )
                    wanted = canonical({"desired": effective})
                    # Read-compare instead of an fsync'd rewrite every 0.2 s: it
                    # still repairs a control.json the sandboxed trainer changed.
                    if not holds(home / "control.json", wanted):
                        atomic_write(home / "control.json", wanted)
                    try:
                        # The whole tree (scope wrapper, helpers), not one PID.
                        usage = process_tree_usage(process.pid)
                    except (FileNotFoundError, ProcessLookupError):
                        break
                    usage.pop("pids", None)
                    scope.sample()
                    if usage["rss_bytes"] > memory_limit:
                        # Hard security boundary: kill now, continue later.
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                        memory_killed = True
                        break
                    if (
                        soft_armed
                        and soft_since is None
                        and usage["rss_bytes"] > memory_limit * SOFT_MEMORY_FRACTION
                    ):
                        # Soft limit: checkpoint and stop at the next update.
                        soft_since = now
                        write(home / "control.json", {"desired": "stop"})
                    delay = quota.sample(usage["cpu_seconds"])
                    if frozen_until is not None and (
                        now >= frozen_until or desired == "stop"
                    ):
                        os.killpg(process.pid, signal.SIGCONT)
                        frozen_until = None
                    if frozen_until is None and delay > 0.02 and desired != "stop":
                        os.killpg(process.pid, signal.SIGSTOP)
                        frozen_until = now + min(delay, 1)
                    trainer = (
                        read(home / "trainer.json")
                        if (home / "trainer.json").is_file()
                        else {"step": step, "state": "starting"}
                    )
                    write(
                        home / "state.json",
                        {
                            "state": trainer["state"],
                            "step": trainer["step"],
                            "pid": os.getpid(),
                            "child_pid": process.pid,
                            "desired": desired,
                            "thermal_pause": thermal_pause,
                            "gpu": gpu,
                            "cpu_temperature_c": cpu_temp,
                            "resources": usage,
                            "limits": {
                                "cpu_fraction": 0.5,
                                "ram_bytes": memory_limit,
                                "ram_fraction": 0.5,
                            },
                        },
                        durable=False,  # sampled every 0.2 s
                    )
                    if soft_since is not None:
                        # Keep sampling (the hard limit stays armed) while the
                        # trainer saves; the kill only ends a hung stop.
                        if now - soft_since >= 30:
                            with contextlib.suppress(ProcessLookupError):
                                os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                        else:
                            time.sleep(0.2)
                    elif desired == "stop":
                        try:
                            process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                            stop_killed = True
                    else:
                        time.sleep(0.2)
                process.wait()
                returncode = process.returncode
                cause = memory_exit(returncode, scope, killed=stop_killed)
                if cause is None and memory_killed:
                    cause = "memory_oom"
                elif cause is None and soft_since is not None:
                    cause = "memory_soft"
                if cause:
                    deferrals += 1
                    deferral = cause
                    pause = min(
                        MEMORY_BACKOFF_SECONDS[1],
                        MEMORY_BACKOFF_SECONDS[0] * 2 ** (deferrals - 1),
                    )
                    retry_at = time.monotonic() + pause
                    log.write(
                        (
                            f"[ugin limits] memory deferral ({cause}, exit "
                            f"{returncode}); continuing from the newest checkpoint "
                            f"in {pause} s\n"
                        ).encode()
                    )
            process = None
            if returncode and not stopped and not cause:
                failures += 1
                if failures > retries:
                    raise RuntimeError("Trainer failed repeatedly; inspect trainer.log")
            plan_at(home)
    except Exception as exc:
        write(
            home / "state.json",
            {"state": "error", "error": str(exc), "step": latest(home)[0]},
        )
        raise
    finally:
        if process is not None and process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGCONT)
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for sig, old in handlers.items():
            signal.signal(sig, old)
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init")
    for name in ("home", "config", "data"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--initializer")
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--focus-domain")
    for name in ("run", "start", "pause", "resume", "stop", "status"):
        p = sub.add_parser(name)
        p.add_argument("--home", required=True)
        if name in ("run", "start"):
            p.add_argument("--max-seconds", type=int, default=86400)
    args = vars(parser.parse_args())
    operation = args.pop("command")
    home = Path(args["home"]).resolve()
    if operation == "init":
        result = initialize(**args)
    elif operation == "run":
        result = run(**args)
    elif operation == "start":
        command(home, "run")
        with (home / "service.log").open("ab") as log:
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "ugin.trainservice",
                    "run",
                    "--home",
                    str(home),
                    "--max-seconds",
                    str(args["max_seconds"]),
                ],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        result = {"started_pid": child.pid, "home": str(home)}
    elif operation == "status":
        result = read(home / "state.json") | {"request": read(home / "request.json")}
    else:
        command(home, {"pause": "pause", "resume": "run", "stop": "stop"}[operation])
        result = {"requested": operation}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

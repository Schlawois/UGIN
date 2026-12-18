"""Fixed local resource boundary around the worker's own trainer subprocess."""

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .resourceguard import (
    MEMORY_EXIT_CODE,
    SOFT_MEMORY_FRACTION,
    THERMAL_PAUSE_C,
    THERMAL_RESUME_C,
    CPUQuota,
    ResourceDeferred,
    ScopeMemory,
    gpu_status,
    hardware,
    memory_exit,
    process_tree_usage,
    process_usage,
    ps_tree_usage,
)
from .trainservice import cpu_temperature, read, write

# Jobs whose last attempt in this process ended at the soft RAM limit: the
# next attempt runs with only the hard limit armed (the soft stop is a
# one-time early warning, never a standing ceiling).
_SOFT_STOPPED: set[str] = set()


def launch_command(command, control):
    if command[:4] != [sys.executable, "-m", "ugin.modeltrain", "train"]:
        raise ValueError("Worker resource boundary accepts only the fixed trainer")
    if sys.platform == "linux":
        prefix = [sys.executable, "-m", "ugin.resourcechild", "--operation", "train"]
    elif sys.platform == "win32":
        prefix = [sys.executable, "-m", "ugin.windowsworkerchild"]
    elif sys.platform == "darwin":
        prefix = [sys.executable, "-m", "ugin.posixworkerchild"]
    else:
        raise RuntimeError("Worker resource limits require Linux, Windows or macOS")
    return [*prefix, *command[4:], "--control-dir", str(control)]


def stop_tree(process):
    if sys.platform == "darwin":
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    elif sys.platform == "linux":
        try:
            pids = process_tree_usage(process.pid)["pids"]
        except (FileNotFoundError, ProcessLookupError):
            pids = []
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    else:
        # The fixed Windows child owns a noninherited KILL_ON_JOB_CLOSE handle.
        # Killing that process closes it and terminates its job descendants.
        process.kill()
    process.wait(timeout=10)


def run(
    command, root, deadline, failed, device, desired=lambda: "run", need_bytes=0,
    soft_key=None,
):
    """Run one leased task; failure, timeout or resource excess prevents upload.

    Memory is no failure (decision 14): above the soft limit the trainer is
    asked to checkpoint and stop, above the hard 50 % budget it is killed; an
    allocator exit (75) or a confirmed cgroup OOM kill counts the same. All
    of these raise ResourceDeferred, so the job is handed back and continues
    from its last uploaded checkpoint instead of failing.

    The soft stop needs somewhere to continue from: it is armed only with
    ``soft_key`` (a streaming worker's job id), and not twice in a row for
    one key; otherwise only the hard limit applies.
    """
    soft_armed = soft_key is not None and soft_key not in _SOFT_STOPPED
    _SOFT_STOPPED.discard(soft_key)
    root = Path(root)
    control = root / "control"
    control.mkdir()
    command = launch_command(command, control)
    initial_request = desired()
    if initial_request not in ("run", "pause", "stop"):
        raise ValueError("Invalid authenticated worker control")
    write(control / "control.json", {"desired": initial_request})
    linux = sys.platform == "linux"
    # Linux and macOS: sampled process tree (proc / ps); Windows: job object.
    sampled = linux or sys.platform == "darwin"
    tree_usage = process_tree_usage if linux else ps_tree_usage
    environment = dict(os.environ)
    if linux:
        # The trainer dies with its worker (crash, pulled USB stick), even
        # while SIGSTOPped by the throttle: resourcechild sets SIGKILL as its
        # parent-death signal, which survives the systemd-run exec. (No
        # preexec_fn: this process runs heartbeat and streaming threads.)
        environment["UGIN_DEATH_SIGNAL"] = "KILL"
        if shutil.which("bwrap"):  # writes only in this job's own folder
            environment["UGIN_SANDBOX_RW"] = str(root.resolve())
    memory = None
    quota = None
    if sampled:
        host = hardware()
        own = (
            process_usage(os.getpid())["rss_bytes"]
            if linux
            else ps_tree_usage(os.getpid())["rss_bytes"]
        )
        memory = int(host["ram_bytes"] * 0.5) - max(64 * 1024**2, own + 32 * 1024**2)
        if memory < 512 * 1024**2:
            raise RuntimeError("Not enough RAM for a bounded worker")
        environment["UGIN_RESOURCE_RAM_BYTES"] = str(memory)
        if need_bytes:
            environment["UGIN_RESOURCE_NEED_BYTES"] = str(int(need_bytes))
        quota = CPUQuota(host["cpu_capacity"])
    report = {
        "platform": sys.platform,
        "cpu_fraction": 0.5,
        "ram_fraction": 0.5,
        "ram_limit_bytes": memory,
        "gpu_allocator_fraction": 0.85 if device.startswith("cuda") else None,
        "enforcement": (
            "linux_sampled_process_tree" if linux
            else "posix_sampled_process_tree" if sampled else "windows_job_object"
        ),
        "state": "starting",
        "peak_rss_bytes": 0 if sampled else None,
        "thermal_pause": False,
    }
    report_path = root / "resources.json"
    write(report_path, report)
    process = None
    frozen = False
    thaw_at = 0.0
    next_sensor = 0.0
    next_save = 0.0
    thermal = False
    owner_stop_at = None
    last_control = None
    forced_stop = False
    soft_stop_at = None  # cooperative stop requested at the soft memory limit
    scope = None
    try:
        if initial_request == "stop":
            report.update(state="stopped", desired="stop", forced_stop=False)
            return
        if failed.is_set():
            raise PermissionError("Lease lost; stopping worker")
        if time.monotonic() >= deadline:
            raise TimeoutError("Worker time budget exhausted")
        with (root / "training.log").open("w") as log:
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                shell=False,
                start_new_session=sampled,
                env=environment,
            )
            if linux:
                scope = ScopeMemory(process.pid)
            while process.poll() is None:
                now = time.monotonic()
                requested = desired()
                if requested not in ("run", "pause", "stop"):
                    raise ValueError("Invalid authenticated worker control")
                if requested == "stop" and owner_stop_at is None:
                    owner_stop_at = min(deadline, now + 15)
                if failed.is_set():
                    raise PermissionError("Lease lost; stopping worker")
                if owner_stop_at is not None and now >= owner_stop_at:
                    stop_tree(process)
                    forced_stop = True
                    break
                if soft_stop_at is not None and now >= soft_stop_at:
                    stop_tree(process)
                    raise ResourceDeferred(
                        "memory_soft", "Worker trainer did not stop at the soft RAM limit"
                    )
                if now >= deadline:
                    raise TimeoutError("Worker time budget exhausted")
                if now >= next_sensor:
                    gpu = (
                        gpu_status()
                        if device.startswith("cuda")
                        else {"status": "not_used"}
                    )
                    temperatures = [v["temperature_c"] for v in gpu.get("devices", [])]
                    cpu = cpu_temperature()  # Linux sysfs, Windows CIM best effort
                    if cpu is not None:
                        temperatures.append(cpu)
                    if temperatures and max(temperatures) >= THERMAL_PAUSE_C:
                        thermal = True
                    elif temperatures and max(temperatures) <= THERMAL_RESUME_C:
                        thermal = False
                    report.update(gpu=gpu, cpu_temperature_c=cpu, thermal_pause=thermal)
                    next_sensor = now + 3
                effective = (
                    "stop"
                    if owner_stop_at is not None or soft_stop_at is not None
                    else ("pause" if requested == "pause" or thermal else "run")
                )
                if effective != last_control:
                    write(control / "control.json", {"desired": effective})
                    last_control = effective
                report["desired"] = requested
                if sampled:
                    try:
                        usage = tree_usage(process.pid)
                    except (FileNotFoundError, ProcessLookupError):
                        break
                    report["peak_rss_bytes"] = max(
                        report["peak_rss_bytes"], usage["rss_bytes"]
                    )
                    report["resources"] = usage
                    if scope is not None:
                        scope.sample()
                    if usage["rss_bytes"] > memory:
                        # Hard boundary: the finally block kills the tree.
                        raise ResourceDeferred(
                            "memory_oom", "Worker exceeded the fixed 50% RAM budget"
                        )
                    if (
                        soft_armed
                        and soft_stop_at is None
                        and owner_stop_at is None
                        and usage["rss_bytes"] > memory * SOFT_MEMORY_FRACTION
                    ):
                        # Checkpoint and stop at the next update (the control
                        # file is rewritten below); a hung trainer is killed.
                        soft_stop_at = now + 30
                        report["soft_memory_stop"] = True
                        write(control / "control.json", {"desired": "stop"})
                        last_control = "stop"
                    delay = quota.sample(usage["cpu_seconds"])
                    should_freeze = effective == "pause" or delay > 0.02
                    if frozen and not should_freeze and now >= thaw_at:
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGCONT)
                        frozen = False
                    elif not frozen and should_freeze:
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(process.pid, signal.SIGSTOP)
                        frozen = True
                        thaw_at = now + min(delay, 1)
                elif (control / "windows-limits.json").is_file():
                    report["native_limits"] = read(control / "windows-limits.json")
                    report["ram_limit_bytes"] = report["native_limits"][
                        "ram_limit_bytes"
                    ]
                if now >= next_save:
                    report["state"] = "running"
                    write(report_path, report)
                    next_save = now + 1
                failed.wait(0.1)
            process.wait(timeout=10)
            if not forced_stop:
                cause = (
                    memory_exit(process.returncode, scope)
                    if linux
                    else "memory_alloc"
                    if process.returncode == MEMORY_EXIT_CODE
                    else None
                )
                if cause is None and soft_stop_at is not None:
                    cause = "memory_soft"
                if cause:
                    raise ResourceDeferred(
                        cause,
                        f"Worker training paused by the RAM limit ({cause}); "
                        "continue from the last checkpoint",
                    )
            if process.returncode and not forced_stop:
                raise RuntimeError(f"Training failed; see {root / 'training.log'}")
            if not sampled and (control / "windows-limits.json").is_file():
                report["native_limits"] = read(control / "windows-limits.json")
                report["ram_limit_bytes"] = report["native_limits"]["ram_limit_bytes"]
            elif not sampled and not forced_stop:
                raise RuntimeError("Windows worker did not establish its native limits")
        report["state"] = "stopped" if owner_stop_at is not None else "completed"
        report["forced_stop"] = forced_stop
    except BaseException as exc:
        report.update(
            state="memory_deferred" if isinstance(exc, ResourceDeferred) else "failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        if isinstance(exc, ResourceDeferred):
            report["reason"] = exc.reason
            if exc.reason == "memory_soft" and soft_key is not None:
                _SOFT_STOPPED.add(soft_key)
        raise
    finally:
        if process is not None and process.poll() is None:
            stop_tree(process)
        write(report_path, report)

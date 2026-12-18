"""Fixed owner-side limits for the local Linux training service."""

import ctypes
import functools
import math
import os
import subprocess
import time
from pathlib import Path

# Thermal thresholds for the training service, worker monitor, bounded tasks
# (curriculum pilots/post-processing, self-improvement, workflows) and the
# older cycle runner via ThermalGuard; the legacy learner reads the same values
# from config/policy.json. Pause at THERMAL_PAUSE_C, continue at or below
# THERMAL_RESUME_C. 90 degC since the owner decision of 2026-10-26
# (docs/ENTSCHEIDUNGEN.md, item 11); maintenance caps the pause at 95 degC.
THERMAL_PAUSE_C = 90
THERMAL_RESUME_C = 75

# Decision 14: resource limits never abort work and never lose it. Memory and
# heat events are deferrals (pause, slow down, continue later from the last
# checkpoint, in smaller steps if needed), never failed or refuted runs. The
# 50 % RAM/CPU caps and 90/75 degC stay the fixed security boundary; only the
# reaction is classified here. Decisions are made by supervisor code; a
# trainer's own report is a hint confirmed by its exit code or the cgroup.
DEFERRAL_REASONS = ("memory_soft", "memory_oom", "memory_alloc", "thermal_wait")
# Trainer exit status for an exhausted allocator (EX_TEMPFAIL).
MEMORY_EXIT_CODE = 75
# Below the hard kill at 100 % of the budget, a supervisor that can reach the
# trainer's control file asks it to checkpoint and stop at this fraction.
SOFT_MEMORY_FRACTION = 0.88
# An in-process thermal pause whose sensors stop giving readings this long
# ends as a stop (retry later) instead of blocking its caller forever.
SENSOR_LOSS_SECONDS = 3600


class ResourceDeferred(RuntimeError):
    """A run paused by a resource limit; retry later from its last checkpoint.

    Subclass of RuntimeError so older callers still stop on it; newer callers
    catch it first and wait instead of recording a failure.
    """

    def __init__(self, reason, message=None):
        if reason not in DEFERRAL_REASONS:
            raise ValueError("Unknown resource deferral reason")
        super().__init__(message or f"Resource limit reached ({reason}); retry later")
        self.reason = reason


class ThermalGuard:
    """Hysteresis over CPU (and, for CUDA work, GPU) sensors.

    Missing sensors give no reading and never pause; that is reported as
    ``readings == []`` rather than as a safe temperature.
    """

    def __init__(self, gpu=False, interval=3.0, cpu_sensor=None, gpu_sensor=None):
        self.gpu, self.interval = gpu, interval
        self.cpu_sensor, self.gpu_sensor = cpu_sensor, gpu_sensor
        self.paused, self.readings, self.next = False, [], 0.0
        self.pauses = 0

    def update(self, now):
        """Return (paused, changed) after a sensor read if one is due."""
        if now < self.next:
            return self.paused, False
        self.next = now + self.interval
        if self.cpu_sensor is None:
            from .trainservice import cpu_temperature

            self.cpu_sensor = cpu_temperature
        readings = []
        if self.gpu:
            status = (self.gpu_sensor or gpu_status)()
            readings += [d["temperature_c"] for d in status.get("devices", [])]
        cpu = self.cpu_sensor()
        if cpu is not None:
            readings.append(cpu)
        self.readings = readings
        before = self.paused
        if readings and max(readings) >= THERMAL_PAUSE_C:
            self.paused = True
        elif readings and max(readings) <= THERMAL_RESUME_C:
            self.paused = False
        if self.paused != before:
            self.pauses += self.paused
        return self.paused, self.paused != before

    def hold(self, clock=None, sleep=None, max_seconds=None, stop=None,
             blind_seconds=SENSOR_LOSS_SECONDS):
        """Block in-process work while too hot; returns the seconds waited.

        A pause stays latched while sensors give no reading (no safe value is
        assumed). By default the wait has no time limit (decision 14: heat
        pauses, it never aborts); an explicit ``max_seconds`` ends it as an
        InterruptedError, and so does ``stop()`` returning true (owner stop).
        A latched pause without any reading for ``blind_seconds`` cannot end
        by itself (sensor lost mid-pause): it ends as an InterruptedError too,
        a stop to be retried later, so no caller blocks forever.
        """
        clock, sleep = clock or time.monotonic, sleep or time.sleep
        started = clock()
        paused, _ = self.update(started)
        seen = started  # last time a sensor gave a reading
        while paused:
            if stop is not None and stop():
                raise InterruptedError("Owner stop during a thermal pause")
            now = clock()
            if max_seconds is not None and now - started >= max_seconds:
                raise InterruptedError("Thermal pause exceeded its wait limit")
            if blind_seconds is not None and now - seen >= blind_seconds:
                raise InterruptedError("Thermal sensors gave no reading during a pause")
            sleep(self.interval)
            now = clock()
            paused, _ = self.update(now)
            if self.readings:
                seen = now
        return clock() - started


def hardware():
    cpus = (
        sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else list(range(os.cpu_count() or 1))  # macOS: no affinity API
    )
    total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return {"cpus": cpus, "cpu_capacity": len(cpus), "ram_bytes": total}


def process_usage(pid):
    raw = (Path("/proc") / str(pid) / "stat").read_text()
    fields = raw[raw.rfind(")") + 2 :].split()
    ticks = os.sysconf("SC_CLK_TCK")
    return {
        "cpu_seconds": (int(fields[11]) + int(fields[12])) / ticks,
        "rss_bytes": int(fields[21]) * os.sysconf("SC_PAGE_SIZE"),
    }


def _cpu_time(text):
    """ps TIME ([[dd-]hh:]mm:ss[.xx]) in seconds."""
    days, _, clock = text.rpartition("-")
    parts = [float(x) for x in clock.split(":")]
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + part
    return seconds + (int(days) * 86400 if days else 0)


def ps_tree_usage(pid):
    """Portable (macOS/Linux) snapshot of a process tree via ``ps``."""
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss=,time="],
                         capture_output=True, text=True, timeout=10, check=True).stdout
    rows = {}
    children: dict[int, list[int]] = {}
    for line in out.splitlines():
        fields = line.split()
        if len(fields) != 4:
            continue
        child, parent = int(fields[0]), int(fields[1])
        rows[child] = (int(fields[2]) * 1024, _cpu_time(fields[3]))
        children.setdefault(parent, []).append(child)
    if pid not in rows:
        raise ProcessLookupError(pid)
    pids, stack = [], [pid]
    while stack:
        current = stack.pop()
        pids.append(current)
        stack.extend(children.get(current, []))
    return {"rss_bytes": sum(rows[p][0] for p in pids if p in rows),
            "cpu_seconds": sum(rows[p][1] for p in pids if p in rows),
            "pids": pids}


@functools.cache
def _proc_units():
    return os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE")


def _tree_stat(path):
    """(parent, start time, ticks incl. reaped children, RSS pages) of one
    /proc stat file. Parsed as bytes: comm may hold any bytes, not UTF-8."""
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        raw = chunk = os.read(fd, 4096)
        while len(chunk) == 4096:
            chunk = os.read(fd, 4096)
            raw += chunk
    finally:
        os.close(fd)
    fields = raw[raw.rfind(b")") + 2 :].split()
    return (
        int(fields[1]),
        int(fields[19]),
        int(fields[11]) + int(fields[12]) + int(fields[13]) + int(fields[14]),
        max(0, int(fields[21])),
    )


def process_tree_usage(pid, *, proc="/proc"):
    """Sum a live process and all visible descendants, across process groups.

    CPU includes each process's already waited-for children, so work is not
    forgotten after a solver exits and its parent reaps it. Shared resident
    pages can be counted more than once: the RSS sum is intentionally
    conservative. This /proc snapshot is a monitor, not a cgroup boundary;
    very short-lived or reparented processes may escape an individual sample.
    ``proc`` is for tests only.
    """
    if type(pid) is not int or pid <= 0:
        raise ValueError("A positive process ID is required")
    root = f"{proc}/{pid}/stat"
    initial = _tree_stat(root)
    snapshot = {pid: initial}
    children: dict[int, list[int]] = {}
    with os.scandir(proc) as entries:
        for entry in entries:
            name = entry.name
            if not name.isdecimal():
                continue
            identifier = int(name)
            if identifier == pid:
                continue
            try:
                status = _tree_stat(f"{proc}/{name}/stat")
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
            snapshot[identifier] = status
            children.setdefault(status[0], []).append(identifier)
    # A PID may be reused while /proc is being read. Do not charge an unrelated
    # process to the supervised run or silently switch to supervising that PID.
    if _tree_stat(root)[1] != initial[1]:
        raise ProcessLookupError("Supervised process was replaced during sampling")
    selected = set()
    pending = [pid]
    while pending:
        identifier = pending.pop()
        if identifier in selected:
            continue
        selected.add(identifier)
        pending.extend(children.get(identifier, ()))
    ticks, page = _proc_units()
    return {
        "cpu_seconds": sum(snapshot[p][2] for p in selected) / ticks,
        "rss_bytes": sum(snapshot[p][3] for p in selected) * page,
        "process_count": len(selected),
        "pids": sorted(selected),
    }


def available_ram(path="/proc/meminfo"):
    """MemAvailable in bytes, or None where the kernel does not report it."""
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def estimate_training_bytes(config, rows, device="cpu"):
    """Rough peak RSS of one trainer process for ``rows`` rows per micro-batch.

    Weights, gradients and both AdamW moments (16 bytes per parameter),
    block activations, logits with their gradient, and the runtime itself
    (a CUDA runtime keeps much more host memory). Used to wait for free RAM
    before a start; the hard limits never depend on it.
    """
    parameters = config.parameters()
    context = getattr(config, "context", 0)
    width, layers = getattr(config, "width", 0), getattr(config, "layers", 0)
    activations = rows * context * width * layers * 24
    logits = rows * context * 259 * 4 * 3  # VOCAB, float32: logits, copy, gradient
    runtime = (1024 if str(device).startswith("cuda") else 384) * 1024**2
    return int(16 * parameters + activations + logits + runtime)


def smaller_microbatch(rows, deferrals):
    """Rows per forward/backward pass after memory deferrals at the same settings.

    The first retry keeps the settings (exact resume); every further memory
    deferral halves the micro-batch down to one row. None means unchanged.
    """
    if deferrals < 2:
        return None
    size = max(1, rows >> (deferrals - 1))
    return size if size < rows else None


def parse_memory_events(text):
    """cgroup v2 ``memory.events`` ("oom_kill 2" lines) as a dict of ints."""
    events = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1].isdecimal():
            events[fields[0]] = int(fields[1])
    return events


def _cgroup_of(pid):
    try:
        for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                return line[3:].strip()
    except OSError:
        pass
    return None


class ScopeMemory:
    """Memory events of a child once it runs in its own systemd scope.

    The scope disappears as soon as the child exits (``--collect``), so the
    events are re-read on every sample and the last values are kept. The
    parent slice counts its descendants' OOM kills too: an increase during
    the child's life confirms a SIGKILL nobody here sent (other scopes share
    that slice, so this is only asked about such a kill).
    """

    def __init__(self, pid, root="/sys/fs/cgroup"):
        self.pid, self.root = pid, Path(root)
        self.own = _cgroup_of("self")
        self.scope = None
        self.parent_kills = None
        self.events: dict[str, int] = {}

    def _read(self, folder):
        try:
            return parse_memory_events((folder / "memory.events").read_text())
        except OSError:
            return None

    def sample(self):
        if self.scope is None:
            group = _cgroup_of(self.pid)
            if not group or group == self.own or not group.endswith(".scope"):
                return self.events
            self.scope = self.root / group.lstrip("/")
            parent = self._read(self.scope.parent)
            self.parent_kills = parent.get("oom_kill") if parent else None
        events = self._read(self.scope)
        if events is not None:
            self.events = events
        return self.events

    def oom_killed(self):
        self.sample()
        if self.events.get("oom_kill", 0) > 0:
            return True
        if self.scope is not None and self.parent_kills is not None:
            parent = self._read(self.scope.parent) or {}
            return parent.get("oom_kill", 0) > self.parent_kills
        return False


def launching(pid):
    """True while a child is still the fixed launcher (waiting for the
    compute lease or for free RAM), before it became the actual task."""
    try:
        return b"ugin.resourcechild" in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False


def memory_exit(returncode, scope=None, killed=False):
    """Deferral reason for a child's exit, or None for an ordinary failure.

    Exit status 75 is the trainer's allocator report; a SIGKILL counts only
    when the supervisor did not send it and the cgroup confirms an OOM kill.
    """
    if returncode == MEMORY_EXIT_CODE:
        return "memory_alloc"
    if (
        not killed
        and returncode in (-9, 137)
        and scope is not None
        and scope.oom_killed()
    ):
        return "memory_oom"
    return None


def gpu_status():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if result.returncode:
            return {"status": "unavailable"}
        devices = []
        for line in result.stdout.splitlines():
            temp, used, total, utilization = (float(v.strip()) for v in line.split(","))
            if (
                not all(math.isfinite(v) for v in (temp, used, total, utilization))
                or total <= 0
            ):
                raise ValueError("Invalid GPU metrics")
            devices.append(
                {
                    "temperature_c": temp,
                    "used_mib": used,
                    "total_mib": total,
                    "utilization_percent": utilization,
                }
            )
        return {"status": "measured", "devices": devices}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {"status": "unavailable"}


NVML_LIBRARY = "libnvidia-ml.so.1"


class _NvmlMemory(ctypes.Structure):  # nvmlMemory_v2_t
    _fields_ = [("version", ctypes.c_uint), ("total", ctypes.c_ulonglong),
                ("reserved", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                ("used", ctypes.c_ulonglong)]


class _NvmlUtilization(ctypes.Structure):  # nvmlUtilization_t
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


@functools.cache
def _nvml_library():
    """The initialised NVML library, or None where this process cannot use it."""
    try:
        library = ctypes.CDLL(NVML_LIBRARY)
        return library if library.nvmlInit_v2() == 0 else None
    except (OSError, AttributeError):
        return None


def nvml_gpu_status():
    """gpu_status() read in-process from NVML, the library nvidia-smi queries.

    Only for the trainer's own ThermalGuard: there an nvidia-smi spawn held
    the empty GPU queue ~35 ms every 3 s. An NVML call has no timeout, so
    supervisors, whose loop also enforces the hard RAM limit, keep
    gpu_status(). Any NVML failure gives gpu_status() unchanged.
    """
    nvml, count = _nvml_library(), ctypes.c_uint()
    try:
        if (
            nvml is None
            or nvml.nvmlDeviceGetCount_v2(ctypes.byref(count))
            or not count.value
        ):
            return gpu_status()
        devices = []
        for index in range(count.value):
            handle, temperature = ctypes.c_void_p(), ctypes.c_uint()
            # _v2 leaves the driver's reserve out of "used", as nvidia-smi does
            memory = _NvmlMemory(version=ctypes.sizeof(_NvmlMemory) | 2 << 24)
            usage = _NvmlUtilization()
            if (
                nvml.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle))
                or nvml.nvmlDeviceGetTemperature(handle, 0, ctypes.byref(temperature))
                or nvml.nvmlDeviceGetMemoryInfo_v2(handle, ctypes.byref(memory))
                or nvml.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(usage))
                or not memory.total
            ):
                return gpu_status()
            devices.append(
                {
                    "temperature_c": float(temperature.value),
                    # nvidia-smi rounds MiB up
                    "used_mib": float(math.ceil(memory.used / 2**20)),
                    "total_mib": float(math.ceil(memory.total / 2**20)),
                    "utilization_percent": float(usage.gpu),
                }
            )
        return {"status": "measured", "devices": devices}
    except AttributeError:  # a driver without one of these calls
        return gpu_status()


class CPUQuota:
    """Token accounting in CPU-seconds, including the single-core 50% case."""

    def __init__(self, capacity, fraction=0.5, clock=time.monotonic):
        if not 0 < fraction <= 0.5 or capacity < 1:
            raise ValueError("CPU quota may not exceed 50%")
        self.rate = capacity * fraction
        self.clock = clock
        self.at = clock()
        self.previous = 0.0
        self.tokens = self.rate * 0.25

    def sample(self, consumed):
        now = self.clock()
        elapsed = max(0, now - self.at)
        self.tokens = min(self.rate * 0.5, self.tokens + elapsed * self.rate) - max(
            0, consumed - self.previous
        )
        self.at, self.previous = now, consumed
        return max(0, -self.tokens / self.rate)

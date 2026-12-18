"""Fixed Linux launch boundary; this module never accepts executable code paths."""

import ctypes
import fcntl
import importlib.util
import math
import os
import resource
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

from .resourceguard import available_ram, hardware


def wait_for_ram(need, meminfo="/proc/meminfo", sleep=time.sleep, stream=None):
    """Hold the start while the kernel reports less free RAM than ``need``.

    Decision 14: too little memory pauses a task instead of starting it into
    an OOM kill. No busy polling (at least 5 s between reads, slower while it
    lasts). A supervisor stop still ends the wait: its SIGTERM/SIGKILL, or the
    parent-death signal when the supervisor itself is gone. Returns the
    seconds waited.
    """
    stream = stream or sys.stderr
    waited, delay, announced = 0.0, 5.0, False
    while need > 0:
        free = available_ram(meminfo)
        if free is None or free >= need:
            break
        if not announced:
            print(
                f"[ugin limits] waiting for free RAM: need {need} bytes, "
                f"available {free}",
                file=stream,
                flush=True,
            )
            announced = True
        sleep(delay)
        waited += delay
        delay = min(30.0, delay * 1.5)
    if announced:
        print(f"[ugin limits] free RAM available after {waited:.0f} s",
              file=stream, flush=True)
    return waited


def cgroup_prefix(memory, cpus):
    """systemd user scope with hard memory/CPU limits, or [] when unavailable.

    Unlike RLIMIT_AS this also bounds CUDA processes (resident memory, no
    swap escape). Without a reachable user manager the RLIMIT/monitor path
    stays in force unchanged.
    """
    if os.environ.get("UGIN_NO_CGROUP") == "1" or sys.platform != "linux":
        return []
    tool = shutil.which("systemd-run")
    if not tool:
        return []
    base = [tool, "--user", "--scope", "--quiet", "--collect"]
    try:
        probe = subprocess.run(base + ["true"], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if probe.returncode:
        return []
    return base + [
        "-p",
        f"MemoryMax={int(memory)}",
        "-p",
        "MemorySwapMax=0",
        "-p",
        f"CPUQuota={100 * len(cpus)}%",
        "--",
    ]


KEEP_ENV = ("HOME", "PATH", "LANG", "LANGUAGE", "TZ", "TERM")
KEEP_PREFIXES = ("LC_", "PYTHON", "UGIN_", "CUDA_", "NVIDIA_", "OMP_", "MKL_",
                 "OPENBLAS_", "PYTORCH_", "TORCH_")


def _sandbox_dirs(value, kind):
    folders = [Path(folder) for folder in value.split(os.pathsep)] if value else []
    for path in folders:
        # Read-only inputs may also be a service socket (e.g. the USD's).
        socket = kind == "read-only" and path.is_socket()
        if not path.is_absolute() or not (path.is_dir() or socket) or path.is_symlink():
            raise ValueError(f"Sandbox {kind} paths must be existing absolute dirs")
        if path.resolve() in (Path("/"), Path("/tmp").resolve()) or (
            Path.home().resolve().is_relative_to(path.resolve())  # home or above it
        ):
            raise ValueError(f"Sandbox may not bind /, /tmp or the home folder {kind}")
    return folders


def sandbox_prefix(writable, readable=None):
    """bubblewrap: no network, read-only host, private /tmp, own writable dirs.

    Requested via UGIN_SANDBOX_RW (os.pathsep-separated absolute dirs);
    UGIN_SANDBOX_RO adds read-only inputs that the private /tmp, /run or /dev
    would otherwise hide. The home folder is hidden too, except the UGIN
    package and its Python environment, so user sockets there (input
    methods, app IPC, UGIN's own brain socket) and personal files are out of
    reach. Host sockets (session
    D-Bus, X11, agents under /tmp or /run) and /dev/shm stay out of reach, the
    payload gets its own PID namespace. Fails closed: without bwrap the task
    is refused, never run unconfined.
    """
    if not writable:
        return []
    tool = shutil.which("bwrap")
    if not tool:
        raise RuntimeError("Sandbox requested but bubblewrap is unavailable")
    folders = _sandbox_dirs(writable, "writable")
    inputs = _sandbox_dirs(readable, "read-only")
    prefix = [tool, "--ro-bind", "/", "/", "--dev", "/dev"]
    # Only the GPU nodes of the host /dev; CUDA needs them read-write.
    for node in sorted(Path("/dev").glob("nvidia*")):
        prefix += ["--dev-bind", str(node), str(node)]
    prefix += [
        "--proc", "/proc",
        "--tmpfs", "/dev/shm",
        "--tmpfs", "/run",
        "--tmpfs", "/tmp",
        "--unshare-net",
        "--unshare-ipc",
        "--unshare-pid",
        "--die-with-parent",
        "--unshare-user",
        # Only the variables a trainer needs: no tokens or keys from the
        # owner's shell, no session bus or runtime dir.
        "--clearenv",
    ]
    for name, value in sorted(os.environ.items()):
        if name in KEEP_ENV or name.startswith(KEEP_PREFIXES):
            prefix += ["--setenv", name, value]
    home = Path.home().resolve()
    hide_home = home != Path("/")
    if hide_home:
        prefix += ["--tmpfs", str(home)]
    # The UGIN package and the interpreter environment stay readable wherever
    # they live: in the home, or on a stick under /tmp or /run/media; the rest
    # of the project (e.g. the brain socket in UGINDATA) only through explicit
    # read-only/writable binds.
    needed = {Path(__file__).resolve().parent, Path(sys.prefix).resolve(),
              Path(sys.base_prefix).resolve()}
    import site

    user_site = Path(site.getusersitepackages())
    if site.ENABLE_USER_SITE and user_site.is_dir():  # pip install --user
        needed.add(user_site.resolve())
    for path in sorted(needed):
        if path not in (home, Path("/")):
            prefix += ["--ro-bind", str(path), str(path)]
    # Read-only inputs first: a writable run folder may lie inside one.
    for path in inputs:
        prefix += ["--ro-bind", str(path), str(path)]
    for path in folders:
        prefix += ["--bind", str(path), str(path)]
    if hide_home:  # after the binds below it exist: the empty home is read-only
        prefix += ["--remount-ro", str(home)]
    # The host stays read-only; temporary files go to a private folder inside
    # the first writable directory (disk, not the RAM-backed private /tmp).
    scratch = folders[0] / ".sandbox-tmp"
    scratch.mkdir(mode=0o700, exist_ok=True)
    return prefix + ["--setenv", "TMPDIR", str(scratch), "--"]


def bind_lifetime():
    """Parent-death signal for this process; it survives the exec below.

    The default SIGTERM lets the trainer service save a final checkpoint. A
    worker that throttles the trainer with SIGSTOP asks for SIGKILL instead
    (UGIN_DEATH_SIGNAL=KILL): a stopped process never acts on SIGTERM and
    would stay frozen forever once its worker is gone.
    """
    death = (
        signal.SIGKILL
        if os.environ.pop("UGIN_DEATH_SIGNAL", None) == "KILL"
        else signal.SIGTERM
    )
    parent = os.getppid()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, death, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), "Unable to bind child lifetime to supervisor")
    if os.getppid() != parent or parent == 1:
        raise RuntimeError("Supervisor disappeared during launch")
    return death


def main():
    if sys.platform != "linux":
        raise RuntimeError("Resource-controlled service currently requires Linux")
    args = sys.argv[1:]
    operation = "train"
    if len(args) >= 2 and args[0] == "--operation":
        operation, args = args[1], args[2:]
    if operation not in (
        "train",
        "evaluate",
        "export",
        "lesson-review",
        "graph-search",
        "initialize",
        "grow",
        "calibrate",
        "explore",
        "workflows",
        "model-assess",
        "count-tokens",
    ):
        raise ValueError("Unknown fixed resource-controlled task")
    # Fail closed: where bubblewrap exists every task runs confined; only a
    # foreign stick PC without it keeps the old unconfined launch.
    if not os.environ.get("UGIN_SANDBOX_RW") and shutil.which("bwrap"):
        raise RuntimeError("Task without sandbox folder refused")
    bind_lifetime()
    # One heavy controlled job per local owner, across different home folders.
    # The descriptor deliberately survives exec and is released by the kernel
    # on exit, including after crashes. No stale PID-file guessing is needed.
    lease = os.open(
        f"/tmp/ugin-compute-{os.getuid()}.lock",
        os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
        0o600,
    )
    entry = os.fstat(lease)
    if (
        entry.st_uid != os.getuid()
        or not stat.S_ISREG(entry.st_mode)
        or entry.st_nlink != 1
    ):
        raise RuntimeError("Untrusted local compute lease")
    fcntl.flock(lease, fcntl.LOCK_EX)
    os.set_inheritable(lease, True)
    host = hardware()
    memory = int(host["ram_bytes"] * 0.5) - 64 * 1024**2
    memory = min(memory, int(os.environ.get("UGIN_RESOURCE_RAM_BYTES", str(memory))))
    if memory < 512 * 1024**2:
        raise RuntimeError("Not enough RAM for the bounded training runtime")
    # The supervisor's estimate of what this task needs; never above the hard
    # budget (more could never become available inside the limit anyway).
    need = os.environ.pop("UGIN_RESOURCE_NEED_BYTES", "0")
    wait_for_ram(min(memory, int(need) if need.isdecimal() else 0))
    # CUDA reserves a large virtual address range unrelated to resident RAM.
    # Its real RSS is monitored by the supervisor; a virtual cap would prevent
    # even tiny GPU models from initializing.
    gpu = "--device" in args and args[args.index("--device") + 1] == "cuda"
    torch_spec = importlib.util.find_spec("torch")
    cuda_runtime = bool(
        torch_spec
        and torch_spec.origin
        and (Path(torch_spec.origin).parent / "lib/libtorch_cuda.so").is_file()
    )
    if not gpu and not cuda_runtime:
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    cpus = host["cpus"][: max(1, math.ceil(host["cpu_capacity"] / 2))]
    os.sched_setaffinity(0, cpus)
    os.nice(5)
    os.environ["OMP_NUM_THREADS"] = str(len(cpus))
    os.environ["OPENBLAS_NUM_THREADS"] = str(len(cpus))
    os.environ["MKL_NUM_THREADS"] = str(len(cpus))
    target = {
        "train": ["ugin.modeltrain", "train"],
        "evaluate": ["ugin.modeltrain", "evaluate"],
        "export": ["ugin.lessonworker", "export"],
        "lesson-review": ["ugin.lessonworker", "review"],
        "graph-search": ["ugin.graphlab", "search"],
        "initialize": ["ugin.lessonworker", "initialize"],
        "grow": ["ugin.lessonworker", "grow"],
        "calibrate": ["ugin.lessonworker", "calibrate"],
        "explore": ["ugin.exploreworker"],
        "workflows": ["ugin.learningflows"],
        "model-assess": ["ugin.modeldeploy"],
        "count-tokens": ["ugin.modeltrain", "count-tokens"],
    }[operation]
    command = sandbox_prefix(
        os.environ.get("UGIN_SANDBOX_RW"), os.environ.get("UGIN_SANDBOX_RO")
    ) + [
        sys.executable,
        "-m",
        *target,
        *args,
    ]
    prefix = cgroup_prefix(memory, cpus)
    if prefix:
        # Same PID after exec; PDEATHSIG, affinity, nice and the compute-lease
        # descriptor carry over into the scope.
        print(
            f"[ugin limits] cgroup scope MemoryMax={memory} MemorySwapMax=0 "
            f"CPUQuota={100 * len(cpus)}%",
            file=sys.stderr,
            flush=True,
        )
        os.execv(prefix[0], prefix + command)
    os.execv(command[0], command)


if __name__ == "__main__":
    main()

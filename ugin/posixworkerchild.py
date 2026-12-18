"""macOS (POSIX) fixed trainer bootstrap: lower priority, half the cores.

The supervising worker samples the process tree with ``ps``, throttles it
with SIGSTOP/SIGCONT to about 50 % CPU and stops it above the RAM budget,
like the Linux monitor. macOS offers no cgroups or job objects for a hard
limit, and no unprivileged CPU temperature sensor. A small guard outside the
throttled process group kills the trainer when the worker vanishes (macOS has
no parent-death signal).
"""

import math
import os
import resource
import signal
import sys
import time


def watchdog(worker, group, interval=1.0):
    """Fork a guard; it kills ``group`` once process ``worker`` is gone.

    The guard leaves the trainer's process group, so the throttle's SIGSTOP
    never reaches it, and it ends by itself when the trainer ends.
    """
    trainer = os.getpid()  # stays the same across the exec below
    if os.fork():
        return
    try:
        os.setpgid(0, 0)
        # Reparented to init/launchd: the worker died before the guard started.
        gone = worker == 1
        while not gone:
            time.sleep(interval)
            if os.getppid() != trainer:  # trainer finished; nothing to guard
                break
            try:
                os.kill(worker, 0)
            except (ProcessLookupError, PermissionError):
                # Gone, or its PID now belongs to another user's process.
                gone = True
        if gone:
            os.killpg(group, signal.SIGKILL)
    finally:
        os._exit(0)


def main():
    if sys.platform == "win32":
        raise RuntimeError("Use the Windows worker child on Windows")
    args = sys.argv[1:]
    cores = max(1, math.ceil((os.cpu_count() or 1) / 2))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = str(cores)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.nice(5)
    watchdog(os.getppid(), os.getpgrp())
    os.execv(sys.executable, [sys.executable, "-m", "ugin.modeltrain", "train", *args])


if __name__ == "__main__":
    main()

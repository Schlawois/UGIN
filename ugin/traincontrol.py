"""Cooperative trainer controls; checkpoints contain completed updates only."""

import json
import os
import signal
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .common import atomic_write, canonical
from .resourceguard import ThermalGuard, nvml_gpu_status


def replace_write(path, data):
    """atomic_write without fsync: readers still see the old or the new file
    whole; after a power loss it can be one write behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".ugin-", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class TrainingControl:
    def __init__(self, root=None, gpu=False, thermal=None):
        self.root = Path(root) if root else None
        self.signal_stop = False
        self.written = None  # state of the last status()
        # Every trainer pauses itself at the owner's thermal limit, also when
        # no supervisor freezes it (in-process hubs, workers, device checks).
        # It reads the GPU through NVML in-process: an nvidia-smi spawn here
        # left the GPU idle while it ran.
        self.thermal = thermal or ThermalGuard(gpu=gpu, gpu_sensor=nvml_gpu_status)

    def status(self, state, step, checkpoint=None):
        if self.root:
            # The per-step heartbeat skips fsync (~70 ms each on the HDD);
            # pauses, stops and completion stay durable.
            (replace_write if state == "running" else atomic_write)(
                self.root / "trainer.json",
                canonical(
                    {
                        "state": state,
                        "step": step,
                        "checkpoint": checkpoint,
                        "updated": time.time(),
                    }
                ),
            )
        self.written = state

    def command(self):
        if self.signal_stop:
            return "stop"
        if not self.root:
            return "run"
        value = json.loads((self.root / "control.json").read_text())
        if value.get("desired") not in ("run", "pause", "stop"):
            raise ValueError("Invalid training control command")
        return value["desired"]

    def _thermal_wait(self, step, checkpoint):
        """Checkpoint, then wait until cool; an owner stop still ends the run.

        Decision 14: heat pauses a trainer, it never ends the run, so this
        wait has no time limit (without a control dir the supervisor's own
        stop or kill ends it).
        """
        saved = str(checkpoint())
        self.status("thermal_pause", step, saved)
        hot = True
        while hot:
            if self.command() == "stop":
                self.status("stopped", step, saved)
                return "stop"
            time.sleep(min(self.thermal.interval, 1.0))
            hot, _ = self.thermal.update(time.monotonic())
        return self.command()

    def boundary(self, step, checkpoint):
        desired = self.command()
        hot, _ = self.thermal.update(time.monotonic())
        if desired == "run" and hot:
            desired = self._thermal_wait(step, checkpoint)
            if desired == "stop":
                return True
        if desired != "run":
            saved = str(checkpoint())
            self.status("paused" if desired == "pause" else "stopped", step, saved)
            while desired == "pause":
                time.sleep(0.1)
                desired = self.command()
            if desired == "stop":
                self.status("stopped", step, saved)
                return True
        if self.written != "running":  # else the last step's status already says so
            self.status("running", step)
        return False

    @contextmanager
    def signals(self):
        old = {}
        if self.root and threading.current_thread() is threading.main_thread():

            def stop(*_):
                self.signal_stop = True

            for sig in (signal.SIGTERM, signal.SIGINT):
                old[sig] = signal.signal(sig, stop)
        try:
            yield self
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)

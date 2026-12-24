"""One authoritative control path for the modern curriculum supervisor.

GUI, CLI (train.sh) and the service all write the same request.json and read
the same state.json of a learning home. Whether a supervisor is alive is
decided by the kernel flock on learning.lock, never by a PID or lock file.
Starting never creates a second supervisor and never extends a round budget.
"""

import fcntl
import os
import subprocess
import sys
from pathlib import Path

from . import jail

PROJECT = Path(__file__).resolve().parent.parent


def training_python(project=PROJECT, environ=os.environ):
    value = environ.get("UGIN_TRAINING_PYTHON")
    if not value and (project / ".training-python").is_file():
        value = (project / ".training-python").read_text().splitlines()[0].strip()
    return value or sys.executable


class Supervisor:
    def __init__(self, home, python=None):
        self.home = Path(home).resolve()
        if not (self.home / "plan.sha256").is_file():
            raise ValueError("No initialized learning plan in " + str(self.home))
        self.python = python or training_python()

    @classmethod
    def discover(cls, home):
        """Explicitly configured learning home only; never guessed."""
        if not home:
            return None
        try:
            return cls(home)
        except ValueError:
            return None

    def running(self):
        path = self.home / "learning.lock"
        if not path.exists():
            return False
        with path.open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            fcntl.flock(lock, fcntl.LOCK_UN)
            return False

    def status(self):
        from .learningplan import plan_at, read

        state = read(self.home / "state.json")
        plan = plan_at(self.home)
        value = {
            "backend": "modern-supervisor",
            "home": str(self.home),
            "running": self.running(),
            "desired": read(self.home / "request.json")["desired"],
            "phase": state.get("phase"),
            "level": state.get("level"),
            "rounds_done": len(state.get("rounds", [])),
            "rounds_planned": plan["rounds"],
            "model": read(self.home / "config.json"),
            # Decision 17: subject -> [accepted, recorded] rounds of its expert.
            "experts": {
                path.parent.name: [sum(r.get("accepted", True) for r in rounds), len(rounds)]
                for path in sorted(self.home.glob("experts/*/state.json"))
                for rounds in [read(path)["rounds"]]
            },
            "current": state.get("current"),
            "expert_subject": state.get("expert_subject"),  # only while an expert round of this subject is open
            "error": state.get("error"),
        }
        if state.get("current"):
            training = (
                self.home / state.get("active_training", str(Path(state["current"]) / "training"))
            ).resolve()
            if training.is_relative_to(self.home) and (training / "state.json").is_file():
                value["training"] = read(training / "state.json")
        trainer = (value.get("training") or {}).get("state")
        # Pilot and postprocessing tasks are frozen by bounded_task without
        # writing a paused state, so a requested pause there is "pausing".
        if value["phase"] == "paused" or trainer == "paused":
            value["effective"] = "paused"
        elif value["running"] and value["desired"] == "pause":
            value["effective"] = "pausing"
        else:
            value["effective"] = "running" if value["running"] else value["phase"]
        return value

    def start(self, max_seconds=86400):
        from .learningplan import command

        if type(max_seconds) is not int or not 1 <= max_seconds <= 86400:
            raise ValueError("Invalid learning run deadline")
        command(self.home, "run")
        if self.running():
            return {"status": "resumed", "running": True}
        status = self.status()
        if status["rounds_done"] >= status["rounds_planned"]:
            return {"status": "budget_exhausted", "running": False,
                    "hint": "./train.sh extend --rounds N ist eine eigene Besitzerentscheidung"}
        with (self.home / "supervisor.log").open("ab") as log:
            child = subprocess.Popen(
                jail.prefix("offline", writable=[self.home])
                + [self.python, "-m", "ugin.learningplan", "run", "--home", str(self.home),
                   "--max-seconds", str(max_seconds)],
                cwd=PROJECT,
                env=dict(os.environ, PYTHONPATH=str(PROJECT)),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        return {"status": "started", "pid": child.pid}

    def pause(self):
        from .learningplan import command

        command(self.home, "pause")
        return {"status": "pause_requested"}

    def stop(self):
        from .learningplan import command

        command(self.home, "stop")
        return {"status": "stop_requested"}

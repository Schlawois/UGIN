"""Continuous operation (decision 15): learning and self-improvement without
a time limit, only on this PC.

One runner per home (UGINDATA/continuous); it is alive while it holds the
kernel flock on continuous.lock. It runs fixed slots in a rotation, each as a
normal UGIN child process: a learning-plan round (the plan is extended by a
few rounds when its budget is used up) and a self-improvement cycle (skipped
while nothing is left to try for the champion). A child's time budget ends
the slot, never the runner. Heat and low free RAM make it wait, never stop.
A failing slot backs off (exponentially, at most an hour) while the others
go on.

The owner controls it through request.json (run, pause, stop); pause and stop
reach the active child's home, resume reaches both. SIGTERM (service stop,
emergency stop) ends the children and the runner but leaves the owner's
wish as it is; only an owner stop writes "stop". ./emergency-stop.sh writes
"stop" into every request.json and ends all "python -m ugin..." processes, so
nothing restarts. No autostart is installed (decision 16).
"""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import jail
from .common import atomic_write
from .resourceguard import SENSOR_LOSS_SECONDS, ThermalGuard, available_ram, hardware

PROJECT = Path(__file__).resolve().parent.parent
SLOTS = ("learning", "selfimprove")
# Self-improvement (efficiency first, decision 15) recurs every third slot.
DEFAULT_ROTATION = ["learning", "learning", "selfimprove"]
SLOT_SECONDS = 3600
# While self-improvement has nothing to try, one learning child goes on up to
# learningplan.run's cap instead of a restart every hour; every RECHECK_SECONDS
# the runner looks whether self-improvement has work again and, if so, asks
# the child to stop (as for an owner stop) and hands the turn over.
LONG_SLOT_SECONDS = 86400
RECHECK_SECONDS = 600
EXTEND_ROUNDS = 8
POLL_SECONDS = 1.0
REST_SECONDS = 60
STOP_GRACE_SECONDS = 120
MAX_BACKOFF_SECONDS = 3600
# Wait before a slot while less than this share of the RAM is free.
MIN_FREE_RAM_FRACTION = 0.25
MAX_EVENT_BYTES = 256 * 1024


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    atomic_write(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())


def homes(home):
    """The child homes beside the runner's home (UGINDATA/learning, ...)."""
    return {"learning": Path(home).parent / "learning",
            "selfimprove": Path(home).parent / "selfimprove"}


def initialize(home):
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True)
    if not (home / "request.json").exists():
        write(home / "request.json", {"desired": "stop"})
    if not (home / "state.json").exists():
        write(home / "state.json", {"phase": "stopped", "slot": None,
                                    "rotation": DEFAULT_ROTATION, "position": 0,
                                    "slots": {}, "totals": {}, "since": None})


def desired(home):
    """The owner's wish; an unreadable file (e.g. half written by the
    emergency stop) counts as stop."""
    try:
        value = read(Path(home) / "request.json")["desired"]
    except (OSError, ValueError, KeyError, TypeError):
        return "stop"
    return value if value in ("run", "pause", "stop") else "stop"


def command(home, wish):
    if wish not in ("run", "pause", "stop"):
        raise ValueError("run/pause/stop only")
    write(Path(home) / "request.json", {"desired": wish})


def event(home, kind, **fields):
    """Bounded log: one older file is kept."""
    path = Path(home) / "events.jsonl"
    if path.exists() and path.stat().st_size > MAX_EVENT_BYTES:
        os.replace(path, path.with_name("events.1.jsonl"))
    line = json.dumps({"at": time.time(), "event": kind, **fields}, ensure_ascii=False)
    with path.open("ab+") as stream:
        size = stream.seek(0, os.SEEK_END)
        if size and (stream.seek(size - 1), stream.read(1))[1] != b"\n":
            line = "\n" + line  # after a line torn by a crash
        stream.write((line + "\n").encode())


def events(home, count=10):
    lines = []
    for name in ("events.1.jsonl", "events.jsonl"):
        path = Path(home) / name
        if path.exists():
            lines += path.read_text().splitlines()
    found = []
    for line in lines[-count:]:
        try:
            found.append(json.loads(line))
        except ValueError:
            pass  # a line torn by a crash
    return found


def propagate(home, wish, slot=None):
    """Write the wish into the active child's home (``slot``) or into both."""
    from . import learningplan, selfimprove

    child = homes(home)
    for name in [slot] if slot else SLOTS:
        try:
            if name == "learning" and (child[name] / "plan.sha256").is_file():
                learningplan.command(child[name], wish)
            elif name == "selfimprove" and (child[name] / "champion.json").is_file():
                selfimprove.command(child[name], wish)
        except (OSError, ValueError, KeyError) as error:
            event(home, "propagate_failed", slot=name, wish=wish, detail=str(error)[:300])


def child_desired(home, slot):
    try:
        return read(homes(home)[slot] / "request.json")["desired"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _stamp(path):
    """Which write a file holds: every write replaces it (new inode)."""
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_ino, info.st_mtime_ns


def slot_command(slot, home, seconds=SLOT_SECONDS):
    child = homes(home)[slot]
    if slot == "learning":
        return [sys.executable, "-m", "ugin.learningplan", "run", "--home", str(child),
                "--max-seconds", str(seconds)]
    return [sys.executable, "-m", "ugin.selfimprove", "--home", str(child), "cycle",
            "--max-seconds", str(seconds), "--no-sticks"]


def unavailable(slot, home, state):
    """Why ``slot`` cannot run now, or None."""
    from . import selfimprove
    from .supervisorctl import Supervisor

    child = homes(home)[slot]
    if state["slots"].get(slot, {}).get("retry_at", 0) > time.time():
        return "backoff"
    if slot == "learning":
        if not (child / "plan.sha256").is_file():
            return "not_initialized"
        if Supervisor(child).running():
            return "busy"  # started elsewhere (train.sh, desktop)
        return None
    if not (child / "champion.json").is_file():
        return "not_initialized"
    if selfimprove.cycle_running(child):
        return "busy"  # a cycle started by hand
    try:
        return "exhausted" if selfimprove.exhausted(child) else None
    except (OSError, ValueError, KeyError) as error:
        return f"unreadable: {str(error)[:200]}"


def prepare(slot, home):
    """Before a slot: decision 15 extends a used-up learning plan; the child
    home gets the wish "run"."""
    from .learningplan import extend, plan_at
    from .learningplan import read as read_plan

    child = homes(home)[slot]
    if slot == "learning":
        state = read_plan(child / "state.json")
        if state.get("phase") == "budget_complete" or (
            not state.get("current") and len(state["rounds"]) >= plan_at(child)["rounds"]
        ):
            result = extend(child, EXTEND_ROUNDS)
            event(home, "learning_extended", rounds=EXTEND_ROUNDS,
                  authorized=result["authorized_rounds"], reason="Entscheidung 15")
    propagate(home, "run", slot)


def outcome(slot, code, output):
    """completed, stopped, deferred (resource limit: retry later),
    exhausted or error."""
    if code != 0:
        return "error"
    try:
        result = json.loads(output)
    except ValueError:
        return "completed"
    if not isinstance(result, dict):
        return "completed"
    if result.get("exhausted"):
        return "exhausted"
    if result.get("resource_limited") or "free RAM" in str(result.get("stop_reason", "")):
        return "deferred"
    if "stopped" in result or result.get("phase") == "stopped":
        return "stopped"
    return "completed"


def _bind_to_runner():
    """Children end with the runner (also after SIGKILL): parent-death signal."""
    import ctypes

    ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0)  # PR_SET_PDEATHSIG


class _Runner:
    def __init__(self, home):
        self.home = Path(home)
        self.signals = []
        state = read(self.home / "state.json")
        # The rotation is configurable in state.json; unknown slots are ignored.
        state["rotation"] = [s for s in state.get("rotation") or () if s in SLOTS] \
            or DEFAULT_ROTATION
        state.setdefault("position", 0)
        state.setdefault("slots", {})
        state.setdefault("totals", {})
        state["since"] = state.get("since") or time.time()
        state.update(slot=None, child_pid=None, pid=os.getpid(), started=time.time())
        state.pop("stop_reason", None)
        self.state = state

    def save(self, **changes):
        self.state.update(changes)
        write(self.home / "state.json", self.state)

    def phase(self, value):
        if self.state.get("phase") != value:
            self.save(phase=value)

    def wish(self):
        return "stop" if self.signals else desired(self.home)

    def loop(self):
        self.save(phase="running")
        event(self.home, "start", pid=os.getpid())
        thermal, blind_since, rest_until = ThermalGuard(), None, 0.0
        ram_total = hardware()["ram_bytes"]
        while True:
            wish = self.wish()
            if wish == "stop":
                reason = "signal" if self.signals else "owner"
                self.save(phase="stopped", slot=None, child_pid=None, stopped=time.time(),
                          stop_reason=reason)
                event(self.home, "stop", reason=reason)
                return self.state
            now = time.monotonic()
            if wish == "pause":
                self.phase("paused")
            elif thermal.update(now)[0]:
                # Wait for 75 degC. A sensor lost during the wait could never
                # end it: after the same limit as elsewhere the slots go on
                # (their own guards still pause on any reading).
                if thermal.readings:
                    blind_since = None
                elif blind_since is None:
                    blind_since = now
                elif now - blind_since >= SENSOR_LOSS_SECONDS:
                    event(self.home, "thermal_sensor_lost")
                    thermal, blind_since = ThermalGuard(), None
                self.phase("thermal_wait")
            elif self.low_ram(ram_total):
                self.phase("ram_wait")
            elif now >= rest_until:
                slot = self.next_slot()
                if slot is None:
                    rest_until = now + REST_SECONDS
                    self.phase("resting")
                else:
                    self.run_slot(slot)
            time.sleep(POLL_SECONDS)

    @staticmethod
    def low_ram(total):
        free = available_ram()  # None: the kernel does not report it
        return free is not None and free < MIN_FREE_RAM_FRACTION * total

    def next_slot(self):
        rotation = self.state["rotation"]
        skipped = {}
        for offset in range(len(rotation)):
            index = (self.state["position"] + offset) % len(rotation)
            slot = rotation[index]
            reason = skipped.get(slot) or unavailable(slot, self.home, self.state)
            if reason is None:
                self.state["position"] = (index + 1) % len(rotation)
                return slot
            skipped[slot] = reason
        for slot, reason in skipped.items():
            if self.state["slots"].get(slot, {}).get("skipped") != reason:
                self.state["slots"].setdefault(slot, {})["skipped"] = reason
                self.save()
                event(self.home, "skipped", slot=slot, reason=reason)
        return None

    def run_slot(self, slot):
        entry = self.state["slots"].setdefault(slot, {})
        entry.pop("skipped", None)
        out = self.home / f"{slot}.out"
        log = self.home / f"{slot}.log"
        long_slot = (slot == "learning" and "selfimprove" in self.state["rotation"]
                     and unavailable("selfimprove", self.home, self.state) == "exhausted")
        try:
            prepare(slot, self.home)
            if log.exists() and log.stat().st_size > MAX_EVENT_BYTES * 4:
                os.replace(log, log.with_name(log.name + ".1"))
            with out.open("wb") as stdout, log.open("ab") as stderr:
                child = subprocess.Popen(
                    slot_command(slot, self.home,
                                 LONG_SLOT_SECONDS if long_slot else SLOT_SECONDS), cwd=PROJECT,
                    env=dict(os.environ, PYTHONPATH=str(PROJECT)),
                    stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                    start_new_session=True, preexec_fn=_bind_to_runner)
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
            return self.finish(slot, "error", None, f"{type(error).__name__}: {error}")
        self.save(phase="running", slot=slot, child_pid=child.pid, slot_started=time.time())
        event(self.home, "slot_start", slot=slot, pid=child.pid)
        sent, stop_at, handover, handed = "run", None, False, None
        request = homes(self.home)[slot] / "request.json"
        recheck = time.monotonic() + RECHECK_SECONDS if long_slot else None
        while child.poll() is None:
            wish = self.wish()
            if recheck is not None and wish == sent == "run" and time.monotonic() >= recheck:
                recheck = time.monotonic() + RECHECK_SECONDS
                # Never over an owner's pause or stop written into the slot's home.
                if child_desired(self.home, slot) == "run" and unavailable(
                        "selfimprove", self.home, self.state) is None:
                    handover, recheck = True, None
                    rotation, position = self.state["rotation"], self.state["position"]
                    ahead = rotation[position:] + rotation[:position]
                    # Its turn comes next, then the rotation goes on as before.
                    self.save(position=(position + ahead.index("selfimprove")) % len(rotation))
                    event(self.home, "handover", slot=slot, to="selfimprove")
            if handover and wish == "run":
                owner = child_desired(self.home, slot)
                if owner in ("pause", "stop") and _stamp(request) != handed:
                    # The owner paused or stopped this slot's home during the
                    # handover (portal, train.sh): that wins, as after a slot.
                    command(self.home, owner)
                    event(self.home, "owner_" + owner, slot=slot)
                    handover, wish = False, owner
                else:
                    wish = "stop"  # the child stops by itself, as for an owner stop
            # A starting self-improvement child writes "run" into its home, so
            # a pause or stop is written again until the child has it.
            if wish != sent or (wish != "run" and child_desired(self.home, slot) != wish):
                # Pause and stop reach the active child; resume reaches both.
                propagate(self.home, wish, slot if wish != "run" else None)
                if handover:  # our own write, so an owner's later stop is told apart
                    handed = _stamp(request)
                if wish != sent:
                    stop_at = time.monotonic() if wish == "stop" else None
                sent = wish
                self.phase("paused" if wish == "pause" else "running")
            if stop_at is not None and time.monotonic() - stop_at > STOP_GRACE_SECONDS:
                # It did not stop by itself (checkpoint first): end it.
                try:
                    os.killpg(child.pid, signal.SIGKILL if time.monotonic() - stop_at
                              > STOP_GRACE_SECONDS + 15 else signal.SIGTERM)
                except ProcessLookupError:
                    pass
            time.sleep(POLL_SECONDS)
        owner = child_desired(self.home, slot)
        if sent == "run" and self.wish() == "run" and owner in ("pause", "stop"):
            # The owner stopped or paused this slot's own home directly
            # (portal, train.sh): that becomes the runner's wish too, never
            # undone by the next slot.
            command(self.home, owner)
            event(self.home, "owner_" + owner, slot=slot)
        result = "stopped" if self.wish() == "stop" else outcome(
            slot, child.returncode, out.read_text(errors="replace"))
        detail = None
        if result == "error":  # the end of the child's own log, for the owner
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 300))
                detail = stream.read().decode(errors="replace").strip()
        return self.finish(slot, result, child.returncode, detail)

    def finish(self, slot, result, code, detail=None):
        entry = self.state["slots"].setdefault(slot, {})
        entry.update(last=result, at=time.time(), code=code)
        entry.pop("detail", None)
        if detail:
            entry["detail"] = detail[:300]
        if result in ("error", "deferred"):
            # Errors and resource limits back off; the other slots go on.
            entry["streak"] = entry.get("streak", 0) + 1
            entry["retry_at"] = time.time() + min(MAX_BACKOFF_SECONDS,
                                                  60 * 2 ** (entry["streak"] - 1))
        else:
            entry.pop("streak", None)
            entry.pop("retry_at", None)
        totals = self.state["totals"].setdefault(slot, {})
        totals[result] = totals.get(result, 0) + 1
        self.save(slot=None, child_pid=None)
        event(self.home, "slot_end", slot=slot, outcome=result, code=code,
              **({"detail": detail[:300]} if detail else {}))


def run(home):
    """The runner itself (foreground); one per home."""
    home = Path(home).resolve()
    initialize(home)
    from .flowlock import exclusive

    with (home / "continuous.lock").open("a+") as lock:
        try:
            exclusive(lock)
        except OSError:
            raise RuntimeError("Dauerbetrieb läuft bereits") from None
        runner = _Runner(home)
        # SIGTERM (service stop, emergency stop) and Ctrl+C end the children
        # and the runner, never the owner's wish.
        previous = {s: signal.signal(s, lambda number, _: runner.signals.append(number))
                    for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            return runner.loop()
        except BaseException as error:
            runner.save(phase="error", error=f"{type(error).__name__}: {str(error)[:300]}")
            event(home, "error", detail=str(error)[:300])
            raise
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)


class ContinuousRun:
    """Control of the runner for CLI, desktop and portal; same shape as
    supervisorctl.Supervisor."""

    def __init__(self, home, python=None):
        from .supervisorctl import training_python

        self.home = Path(home).resolve()
        if not (self.home / "state.json").is_file():
            raise ValueError("Kein eingerichteter Dauerbetrieb in " + str(self.home))
        self.python = python or training_python()

    @classmethod
    def discover(cls, home):
        """Explicitly configured home only; never guessed."""
        if not home:
            return None
        try:
            return cls(home)
        except ValueError:
            return None

    def running(self):
        path = self.home / "continuous.lock"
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
        from . import selfimprove
        from .supervisorctl import Supervisor

        state = read(self.home / "state.json")
        running = self.running()
        wish = desired(self.home)
        phase = state.get("phase")
        if not running:
            effective = "error" if phase == "error" else "stopped"
        elif wish == "stop":
            effective = "stopping"
        elif wish == "pause":
            effective = "paused" if phase == "paused" else "pausing"
        else:
            effective = phase if phase in ("thermal_wait", "ram_wait", "resting") else "running"
        value = {
            "backend": "continuous",
            "home": str(self.home),
            "running": running,
            "desired": wish,
            "phase": phase,
            "effective": effective,
            "slot": state.get("slot") if running else None,
            "rotation": state.get("rotation"),
            "slots": state.get("slots", {}),
            "totals": state.get("totals", {}),
            "since": state.get("since"),
            "error": state.get("error"),
            "events": events(self.home),
        }
        child = homes(self.home)
        try:
            supervisor = Supervisor.discover(child["learning"])
            value["learning"] = supervisor.status() if supervisor else None
        except (OSError, ValueError, KeyError) as error:
            value["learning"] = {"error": str(error)[:300]}
        try:
            si = (selfimprove.status(child["selfimprove"])
                  if (child["selfimprove"] / "champion.json").is_file() else None)
            value["selfimprove"] = si and {k: si[k] for k in (
                "champion", "champion_status", "objective", "cost", "cost_relative_to_v0",
                "last_decision", "exhausted", "request")}
        except (OSError, ValueError, KeyError) as error:
            value["selfimprove"] = {"error": str(error)[:300]}
        value["child"] = value.get(value["slot"]) if value["slot"] else None
        return value

    def start(self):
        """Owner start or resume: the wish "run" here and in both child homes."""
        command(self.home, "run")
        propagate(self.home, "run")
        if self.running():
            return {"status": "resumed", "running": True}
        with (self.home / "runner.log").open("ab") as log:
            child = subprocess.Popen(
                jail.prefix("offline", writable=[self.home.parent])
                + [self.python, "-m", "ugin.continuous", "run", "--home", str(self.home)],
                cwd=PROJECT,
                env=dict(os.environ, PYTHONPATH=str(PROJECT)),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        return {"status": "started", "pid": child.pid}

    def pause(self):
        command(self.home, "pause")
        return {"status": "pause_requested"}

    def stop(self):
        command(self.home, "stop")
        return {"status": "stop_requested"}


def pause_training(supervisor, run):
    """The owner's pause reaches everything that trains: the continuous run (None: not set up) and a curriculum
    started beside it with ./train.sh start, which the run does not know."""
    if run is not None and (run.running() or not supervisor.running()):
        done = run.pause()
        return supervisor.pause() if supervisor.running() else done
    return supervisor.pause()


STATES = {"running": "läuft", "pausing": "pausiert gleich", "paused": "pausiert",
          "stopping": "stoppt gleich", "stopped": "aus", "error": "Fehler",
          "thermal_wait": "wartet (zu warm)", "ram_wait": "wartet (zu wenig freier Arbeitsspeicher)",
          "resting": "kurze Pause zwischen zwei Abschnitten"}
SLOT_NAMES = {"learning": "Lernen", "selfimprove": "Selbstverbesserung"}


def summary(status, temperature=None):
    """The owner's short German view of status(); --voll prints everything."""
    lines = [f"Dauerbetrieb: {STATES.get(status['effective'], status['effective'])}"
             + (f" · {temperature:.0f} °C" if temperature is not None else "")]
    if status.get("slot"):
        line = "Gerade: " + SLOT_NAMES.get(status["slot"], status["slot"])
        learning = status.get("learning") or {}
        if status["slot"] == "learning" and learning:
            line += (f" · Lehrplan Runde {learning.get('rounds_done', '?')}/"
                     f"{learning.get('rounds_planned', '?')}")
        lines.append(line)
    model = (status.get("learning") or {}).get("model") or {}
    if model.get("layers"):
        lines.append(f"Modell: {model['layers']} Schichten · Breite {model['width']}")
    experts = (status.get("learning") or {}).get("experts") or {}
    if experts:
        lines.append("Fach-Experten (angenommen/Runden): " + " · ".join(
            f"{name} {accepted}/{rounds}" for name, (accepted, rounds) in sorted(experts.items())))
    if status.get("rotation"):
        lines.append("Wechsel: " + " → ".join(SLOT_NAMES.get(s, s) for s in status["rotation"]))
    done = [f"{SLOT_NAMES.get(slot, slot)} {counts.get('completed', 0)}"
            for slot, counts in sorted((status.get("totals") or {}).items())]
    if done:
        lines.append("Fertig bisher: " + " · ".join(done))
    improve = status.get("selfimprove") or {}
    if improve.get("champion") is not None:
        line = f"Selbstverbesserung: Version {improve['champion']}"
        decision = improve.get("last_decision") or {}
        if decision.get("cycle"):
            line += (f" · letzter Zyklus {decision['cycle']}: "
                     + ("übernommen" if decision.get("accepted") else "nichts übernommen"))
        lines.append(line)
    problems = [status.get("error")] + [
        f"{SLOT_NAMES.get(slot, slot)}: {entry['detail']}"
        for slot, entry in sorted((status.get("slots") or {}).items())
        if entry.get("last") == "error" and entry.get("detail")]
    lines += ["Fehler: " + str(p)[:200] for p in problems if p]
    if not status.get("running") and status.get("desired") != "stop":
        lines.append("Starten: ./dauerbetrieb.sh start")
    lines.append("Alles anzeigen: ./dauerbetrieb.sh status --voll")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("start", "run", "pause", "resume", "stop", "status"))
    parser.add_argument("--home", required=True)
    parser.add_argument("--voll", action="store_true", help="status: alles als JSON")
    args = parser.parse_args()
    home = Path(args.home).resolve()
    if args.action in ("start", "run"):
        initialize(home)
    try:
        control = ContinuousRun(home)
    except ValueError as error:
        raise SystemExit(f"{error}; zuerst ./dauerbetrieb.sh start") from None
    if args.action == "run":
        command(home, "run")  # the owner starts it in the foreground
        propagate(home, "run")
        result = run(home)
    elif args.action == "start":
        result = control.start()
    elif args.action == "resume":
        command(home, "run")
        propagate(home, "run")
        result = control.status()
        if not result["running"]:
            result["hint"] = "Dauerbetrieb läuft nicht: ./dauerbetrieb.sh start"
    elif args.action == "pause":
        result = control.pause()
    elif args.action == "stop":
        result = control.stop()
    else:
        result = control.status()
        if not args.voll:
            from .trainservice import cpu_temperature

            print(summary(result, cpu_temperature()))
            return
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

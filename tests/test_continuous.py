"""Continuous operation (decision 15): rotation, owner control, waits, backoff.

The slots run fake child processes here (no training); they react to their
home's request.json like the real learning plan and self-improvement do.
"""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import roundmemo

from ugin import continuous, learningplan, selfimprove

PROJECT = Path(__file__).resolve().parents[1]
FAKE = r"""
import json, pathlib, sys, time
home, mode = pathlib.Path(sys.argv[1]), sys.argv[2]
(home / "started").write_text("1")
if mode == "fail":
    sys.stderr.write("kaputt\n")
    sys.exit(3)
if mode == "deferred":
    print(json.dumps({"stopped": 1, "resource_limited": "memory_oom"}))
    sys.exit(0)
if mode == "done":
    print(json.dumps({"phase": "budget_complete"}))
    sys.exit(0)
if mode == "overwrite":  # like "selfimprove cycle", which writes "run" at its start
    time.sleep(0.3)
    (home / "request.json").write_text(json.dumps({"desired": "run"}))
    (home / "overwrote").write_text("1")
while json.loads((home / "request.json").read_text())["desired"] != "stop":
    time.sleep(0.02)
print(json.dumps({"phase": "stopped"}))
"""
REAL_SLEEP = time.sleep


class Cool:
    """Thermal guard stand-in: never hot (the real one reads this PC)."""

    def __init__(self, *args, **kwargs):
        self.readings = [50.0]

    def update(self, now):
        return False, False


class RunnerTests(unittest.TestCase):
    def setUp(self):
        roundmemo.enable(self)  # selfimprove.initialize: rows and prepare
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.home = root / "continuous"
        self.learning, self.si = root / "learning", root / "selfimprove"
        learningplan.initialize(self.learning, rounds=1, steps=4, max_level=1)
        selfimprove.initialize(self.si, level=1, steps=10, seeds=(1, 2), confirm_seeds=(3, 4))
        continuous.initialize(self.home)
        continuous.command(self.home, "run")
        self.modes = {"learning": "wait", "selfimprove": "wait"}
        self.patches = [
            patch.object(continuous, "slot_command", lambda slot, home, seconds=None: [
                sys.executable, "-c", FAKE, str(continuous.homes(home)[slot]),
                self.modes[slot]]),
            patch.object(continuous, "POLL_SECONDS", 0.01),
            patch.object(continuous, "REST_SECONDS", 0.05),
            patch.object(continuous, "ThermalGuard", Cool),
            patch.object(continuous, "available_ram", lambda: 10**15),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.temp.cleanup()

    def state(self):
        return continuous.read(self.home / "state.json")

    def wish(self, home):
        return json.loads((home / "request.json").read_text())["desired"]

    def run_script(self, steps, limit=60):
        """Run the runner; each poll checks the next (condition, action)."""
        deadline = time.monotonic() + limit

        def sleep(seconds):
            REAL_SLEEP(0.01)
            if steps and steps[0][0]():
                steps.pop(0)[1]()
            if time.monotonic() > deadline:
                raise AssertionError(f"scenario stuck, {len(steps)} steps left")

        with patch.object(continuous.time, "sleep", sleep):
            result = continuous.run(self.home)
        self.assertEqual(steps, [])
        return result

    def slots_run(self):
        return [e["slot"] for e in continuous.events(self.home, 1000)
                if e["event"] == "slot_start"]

    def test_pause_and_stop_reach_the_active_child_and_resume_both(self):
        selfimprove.command(self.si, "pause")
        seen = {}
        control = continuous.ContinuousRun(self.home)

        def look():
            seen["status"] = control.status()

        result = self.run_script([
            (lambda: (self.learning / "started").exists(), lambda: control.pause()),
            (lambda: self.wish(self.learning) == "pause", look),
            (lambda: True, lambda: continuous.command(self.home, "run")),
            (lambda: self.wish(self.learning) == "run" and self.wish(self.si) == "run",
             control.stop),
        ])
        status = seen["status"]
        self.assertEqual((status["effective"], status["slot"]), ("paused", "learning"))
        self.assertEqual(status["child"]["backend"], "modern-supervisor")
        self.assertEqual(status["selfimprove"]["champion"], 0)
        self.assertEqual(status["selfimprove"]["cost_relative_to_v0"], {"parameters": 1.0})
        self.assertTrue(status["running"])
        self.assertEqual((result["phase"], result["stop_reason"]), ("stopped", "owner"))
        self.assertEqual(self.wish(self.learning), "stop")
        self.assertEqual(self.wish(self.home), "stop")
        self.assertEqual(self.state()["slots"]["learning"]["last"], "stopped")
        after = control.status()
        self.assertEqual((after["running"], after["effective"]), (False, "stopped"))

    def test_a_pause_overwritten_by_a_starting_child_is_written_again(self):
        self.modes["learning"] = "overwrite"
        self.run_script([
            (lambda: (self.learning / "started").exists(),
             lambda: continuous.command(self.home, "pause")),
            (lambda: (self.learning / "overwrote").exists()
             and self.wish(self.learning) == "pause",
             lambda: continuous.command(self.home, "stop")),
        ])
        self.assertEqual(self.wish(self.learning), "stop")

    def test_owner_stop_of_a_slot_home_is_not_undone(self):
        """Training stopped in the portal or by ./train.sh stop stays stopped."""
        result = self.run_script([
            (lambda: (self.learning / "started").exists(),
             lambda: learningplan.command(self.learning, "stop")),
        ])
        self.assertEqual((result["phase"], result["stop_reason"]), ("stopped", "owner"))
        self.assertEqual(self.wish(self.home), "stop")
        self.assertEqual(self.slots_run(), ["learning"])
        self.assertIn("owner_stop", [e["event"] for e in continuous.events(self.home, 100)])

    def test_short_german_status(self):
        status = {"effective": "running", "running": True, "desired": "run",
                  "slot": "learning", "rotation": ["learning", "learning", "selfimprove"],
                  "totals": {"learning": {"completed": 43}, "selfimprove": {"completed": 2}},
                  "learning": {"rounds_done": 353, "rounds_planned": 360},
                  "selfimprove": {"champion": 2, "last_decision": {"cycle": 5, "accepted": False}},
                  "slots": {"selfimprove": {"last": "error", "detail": "kaputt"}}, "error": None}
        text = continuous.summary(status, 57.6)
        self.assertEqual(text.splitlines()[:5], [
            "Dauerbetrieb: läuft · 58 °C",
            "Gerade: Lernen · Lehrplan Runde 353/360",
            "Wechsel: Lernen → Lernen → Selbstverbesserung",
            "Fertig bisher: Lernen 43 · Selbstverbesserung 2",
            "Selbstverbesserung: Version 2 · letzter Zyklus 5: nichts übernommen"])
        self.assertIn("Fehler: Selbstverbesserung: kaputt", text)
        self.assertNotIn("Starten:", text)
        stopped = continuous.summary(status | {"effective": "stopped", "running": False,
                                               "slot": None, "slots": {}})
        self.assertTrue(stopped.startswith("Dauerbetrieb: aus\n"))
        self.assertIn("Starten: ./dauerbetrieb.sh start", stopped)

    def test_busy_or_misconfigured_slots(self):
        import fcntl

        state = continuous.read(self.home / "state.json")
        with (self.si / "cycle.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertEqual(continuous.unavailable("selfimprove", self.home, state), "busy")
            with self.assertRaises(RuntimeError):  # one cycle per home
                selfimprove.run_cycle(self.si)
        self.assertIsNone(continuous.unavailable("selfimprove", self.home, state))
        continuous.write(self.home / "state.json", state | {"rotation": ["selfimprove", "x"]})
        self.assertEqual(continuous._Runner(self.home).state["rotation"], ["selfimprove"])
        continuous.write(self.home / "state.json", state | {"rotation": ["x"]})
        self.assertEqual(continuous._Runner(self.home).state["rotation"],
                         continuous.DEFAULT_ROTATION)
        with (self.home / "events.jsonl").open("a") as stream:
            stream.write('{"torn": ')
        continuous.event(self.home, "after")
        self.assertEqual(continuous.events(self.home)[-1]["event"], "after")

    def test_sigterm_ends_the_child_but_keeps_the_owner_wish(self):
        result = self.run_script([
            (lambda: (self.learning / "started").exists(),
             lambda: os.kill(os.getpid(), signal.SIGTERM)),
        ])
        self.assertEqual(result["stop_reason"], "signal")
        self.assertEqual(self.wish(self.home), "run")  # comes back on the next start
        self.assertEqual(self.wish(self.learning), "stop")
        self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)

    def test_rotation_includes_self_improvement_and_resumes_after_restart(self):
        self.modes = {"learning": "done", "selfimprove": "done"}
        self.run_script([(lambda: len(self.slots_run()) >= 2 and self.state()["slot"] is None,
                          lambda: continuous.command(self.home, "stop"))])
        self.assertEqual(self.slots_run(), ["learning", "learning"])
        since = self.state()["since"]
        continuous.command(self.home, "run")  # restart: the rotation goes on
        self.run_script([(lambda: len(self.slots_run()) >= 6 and self.state()["slot"] is None,
                          lambda: continuous.command(self.home, "stop"))])
        self.assertEqual(self.slots_run(), ["learning", "learning", "selfimprove",
                                            "learning", "learning", "selfimprove"])
        self.assertEqual(self.state()["since"], since)
        self.assertEqual(self.state()["totals"]["selfimprove"], {"completed": 2})

    def test_used_up_learning_plan_is_extended(self):
        self.modes = {"learning": "done", "selfimprove": "done"}
        state = learningplan.read(self.learning / "state.json")
        learningplan.write(self.learning / "state.json", state | {"phase": "budget_complete"})
        self.run_script([(lambda: self.slots_run() and self.state()["slot"] is None,
                          lambda: continuous.command(self.home, "stop"))])
        self.assertEqual(learningplan.plan_at(self.learning)["rounds"],
                         1 + continuous.EXTEND_ROUNDS)
        kinds = [e["event"] for e in continuous.events(self.home, 100)]
        self.assertIn("learning_extended", kinds)

    def test_failing_slot_backs_off_and_the_others_go_on(self):
        self.modes = {"learning": "fail", "selfimprove": "done"}
        self.run_script([(lambda: self.slots_run().count("selfimprove") >= 2
                          and self.state()["slot"] is None,
                          lambda: continuous.command(self.home, "stop"))])
        self.assertEqual(self.slots_run().count("learning"), 1)
        entry = self.state()["slots"]["learning"]
        self.assertEqual((entry["last"], entry["streak"], entry["code"], entry["detail"]),
                         ("error", 1, 3, "kaputt"))
        self.assertGreater(entry["retry_at"], time.time() + 50)
        # Exponential, at most an hour; a resource deferral backs off as well.
        runner = continuous._Runner(self.home)
        waits = []
        for _ in range(8):
            runner.finish("learning", "error", 1)
            waits.append(round(runner.state["slots"]["learning"]["retry_at"] - time.time()))
        self.assertEqual(waits[:4], [120, 240, 480, 960])
        self.assertEqual(waits[-1], 3600)
        runner.finish("learning", "completed", 0)
        self.assertNotIn("retry_at", runner.state["slots"]["learning"])
        self.assertEqual(continuous.outcome("selfimprove", 0, json.dumps(
            {"stopped": 1, "resource_limited": "memory_oom"})), "deferred")
        self.assertEqual(continuous.outcome("learning", 0, json.dumps(
            {"phase": "stopped", "stop_reason": "Learning time budget ended while waiting "
                                                "for free RAM"})), "deferred")
        self.assertEqual(continuous.outcome("selfimprove", 0, json.dumps(
            {"exhausted": {"version": 0}})), "exhausted")
        self.assertEqual(continuous.outcome("learning", 1, ""), "error")

    def test_exhausted_self_improvement_is_skipped(self):
        self.modes = {"learning": "done", "selfimprove": "done"}
        with patch.object(selfimprove, "exhausted", lambda home: {"version": 0}):
            self.run_script([(lambda: len(self.slots_run()) >= 3 and self.state()["slot"] is None,
                              lambda: continuous.command(self.home, "stop"))])
        self.assertEqual(self.slots_run(), ["learning"] * 3)
        self.assertEqual(self.state()["slots"].get("selfimprove", {}).get("last"), None)

    def test_heat_and_low_ram_wait_instead_of_failing(self):
        self.modes = {"learning": "done", "selfimprove": "done"}
        hot = iter([True] * 3)
        free = iter([0] * 3)
        seen = []

        class Hot(Cool):
            def update(self, now):
                return next(hot, False), False

        def record():
            phase = self.state()["phase"]
            if not seen or seen[-1] != phase:
                seen.append(phase)
            return bool(self.slots_run()) and self.state()["slot"] is None

        with patch.object(continuous, "ThermalGuard", Hot), \
                patch.object(continuous, "available_ram", lambda: next(free, 10**15)):
            self.run_script([(record, lambda: continuous.command(self.home, "stop"))])
        self.assertEqual(seen[:2], ["thermal_wait", "ram_wait"])
        self.assertEqual(self.state()["phase"], "stopped")

    def test_lost_sensor_does_not_block_forever(self):
        self.modes = {"learning": "done", "selfimprove": "done"}

        class Blind(Cool):
            def __init__(self, *args, **kwargs):
                self.readings = []
                Blind.made = getattr(Blind, "made", 0) + 1

            def update(self, now):
                return Blind.made == 1, False  # the first guard stays latched

        with patch.object(continuous, "ThermalGuard", Blind), \
                patch.object(continuous, "SENSOR_LOSS_SECONDS", 0.05):
            self.run_script([(lambda: self.slots_run() and self.state()["slot"] is None,
                              lambda: continuous.command(self.home, "stop"))])
        kinds = [e["event"] for e in continuous.events(self.home, 100)]
        self.assertIn("thermal_sensor_lost", kinds)

    def test_discovery_and_child_commands(self):
        self.assertIsNone(continuous.ContinuousRun.discover(None))
        self.assertIsNone(continuous.ContinuousRun.discover(self.home.parent / "missing"))
        self.assertIsNotNone(continuous.ContinuousRun.discover(self.home))
        # ./emergency-stop.sh finds every runner and child by this pattern.
        pattern = re.compile(r"-m ugin([. ]|$)")
        for command in ([sys.executable, "-m", "ugin.continuous", "run", "--home", "x"],
                        *(self.real_command(slot) for slot in continuous.SLOTS)):
            self.assertTrue(pattern.search(" ".join(command)), command)
        self.assertIn("--no-sticks", self.real_command("selfimprove"))  # local only

    def real_command(self, slot):
        self.patches[0].stop()
        try:
            return continuous.slot_command(slot, self.home)
        finally:
            self.patches[0].start()


@unittest.skipUnless(sys.platform == "linux", "flock and process groups")
class ProcessTests(unittest.TestCase):
    """The real runner process (child homes not set up: it rests)."""

    def setUp(self):
        self.marker = f"ugin-continuous-test-{uuid.uuid4().hex}"
        self.temp = tempfile.TemporaryDirectory(prefix=self.marker)
        self.data = Path(self.temp.name)
        self.home = self.data / "continuous"
        continuous.initialize(self.home)
        self.control = continuous.ContinuousRun(self.home, python=sys.executable)
        self.process = None

    def tearDown(self):
        if self.process and self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        self.temp.cleanup()

    def start(self):
        continuous.command(self.home, "run")
        self.process = subprocess.Popen(
            [sys.executable, "-m", "ugin.continuous", "run", "--home", str(self.home)],
            cwd=PROJECT, env=dict(os.environ, PYTHONPATH=str(PROJECT)),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.wait(self.control.running)

    def wait(self, condition, limit=30):
        deadline = time.monotonic() + limit
        while not condition():
            self.assertLess(time.monotonic(), deadline)
            REAL_SLEEP(0.1)

    def test_single_runner_and_sigterm_keeps_the_wish(self):
        self.start()
        with self.assertRaises(RuntimeError):
            continuous.run(self.home)  # the flock allows one runner per home
        self.assertEqual(self.control.start()["status"], "resumed")
        self.wait(lambda: self.control.status()["effective"] in (
            "resting", "thermal_wait", "ram_wait"))
        self.process.send_signal(signal.SIGTERM)
        self.assertEqual(self.process.wait(timeout=30), 0)
        state = continuous.read(self.home / "state.json")
        self.assertEqual((state["phase"], state["stop_reason"]), ("stopped", "signal"))
        self.assertEqual(continuous.desired(self.home), "run")
        self.assertFalse(self.control.running())

    def test_emergency_stop_ends_it_and_nothing_restarts(self):
        self.start()
        command = Path(f"/proc/{self.process.pid}/cmdline").read_bytes().replace(b"\0", b" ")
        self.assertRegex(command.decode(), r"-m ugin([. ]|$)")
        done = subprocess.run(
            ["bash", str(PROJECT / "emergency-stop.sh")], capture_output=True, text=True,
            timeout=60, env=os.environ | {"UGIN_HOME": str(self.data),
                                          "UGIN_PROCESS_PATTERN": self.marker})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIsNotNone(self.process.wait(timeout=15))
        self.assertEqual(continuous.desired(self.home), "stop")
        REAL_SLEEP(1)
        self.assertFalse(self.control.running())
        self.assertEqual(self.control.status()["effective"], "stopped")


if __name__ == "__main__":
    unittest.main()

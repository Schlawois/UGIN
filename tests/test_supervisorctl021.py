"""P1.1: desktop training controls reach the modern curriculum supervisor."""

import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from ugin.app import App
from ugin.common import Denied
from ugin.learningplan import initialize, read
from ugin.supervisorctl import Supervisor


def message(op, params=None):
    return {"op": op, "params": params or {}}


class DiscoveryTests(unittest.TestCase):
    def test_no_plan_means_no_supervisor_and_legacy_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(Supervisor.discover(None))
            self.assertIsNone(Supervisor.discover(Path(tmp) / "missing"))
            app = App(Path(tmp) / "app")
            try:
                self.assertIsNone(app.supervisor)
                self.assertIsNone(app.status()["supervisor"])
            finally:
                app.close()


@unittest.skipUnless(
    sys.platform == "linux" and importlib.util.find_spec("torch"),
    "Integrated Linux supervisor with optional Torch",
)
class DesktopSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        config = self.root / "config.json"
        config.write_text(json.dumps({
            "width": 16, "layers": 1, "heads": 2, "context": 192,
            "expansion": 3, "checkpoint_blocks": False,
        }))
        self.home = self.root / "learning"
        initialize(self.home, rounds=1, steps=4000, max_level=1, config=config,
                   meta_steps=1)
        self.env = patch.dict(os.environ, {"UGIN_TRAINING_PYTHON": sys.executable})
        self.env.start()
        self.app = App(self.root / "app", learning_home=self.home)

    def tearDown(self):
        from ugin.continuous import ContinuousRun

        run = ContinuousRun.discover(self.root / "continuous")
        if run is not None and run.running():  # the buttons drive the continuous run
            run.stop()
            self.wait(lambda: not run.running(), 180)
        try:
            if self.app.supervisor and self.app.supervisor.running():
                self.app.supervisor.stop()
                self.wait(lambda: not self.app.supervisor.running(), 120)
        finally:
            self.app.close()
            self.env.stop()
            self.temp.cleanup()

    def wait(self, predicate, seconds=90):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            value = predicate()
            if value:
                return value
            time.sleep(0.2)
        status = self.app.status()["supervisor"]
        if (status.get("training") or {}).get("thermal_pause"):
            # The owner-set 90/75 degC guard holds training; nothing to prove here.
            self.skipTest("CPU thermal pause active: " + str(status["training"].get("cpu_temperature_c")))
        log = self.home / "supervisor.log"
        self.fail("Condition not reached; status: " + str(status) + "; log: "
                  + (log.read_text()[-1500:] if log.exists() else "none"))

    def call(self, op):
        return self.app.handle(os.getuid(), message(op))

    def test_start_pause_resume_stop_through_desktop_api(self):
        uid = os.getuid()
        self.assertEqual(self.call("learning.start")["status"], "started")
        self.wait(self.app.supervisor.running)
        # A second start never creates a parallel supervisor.
        self.assertEqual(self.call("learning.start")["status"], "resumed")
        self.assertIsNone(self.app.learner.thread)
        status = self.app.handle(uid, message("status"))["supervisor"]
        self.assertTrue(status["running"])
        self.assertEqual(status["backend"], "modern-supervisor")
        # Wait until real training updates happen in the round's trainer.
        # Main training (after the learning-rate pilots) reports real steps.
        self.wait(
            lambda: (s := self.app.status()["supervisor"])["phase"] == "training"
            and (s.get("training") or {}).get("state") in ("running", "paused")
            and s["training"]["step"] >= 1
            and not s["training"].get("thermal_pause"),
            300,
        )
        self.call("learning.pause")
        self.wait(lambda: read(self.home / "request.json")["desired"] == "pause", 30)
        self.wait(lambda: self.app.status()["supervisor"]["effective"] == "paused", 120)
        step = self.app.status()["supervisor"]["training"]["step"]
        time.sleep(3)
        self.assertEqual(self.app.status()["supervisor"]["training"]["step"], step)
        self.assertEqual(self.call("learning.start")["status"], "resumed")
        self.assertEqual(read(self.home / "request.json")["desired"], "run")
        self.wait(lambda: self.app.status()["supervisor"]["training"]["step"] > step, 120)
        self.call("learning.stop")
        self.wait(lambda: not self.app.supervisor.running(), 180)
        final = self.app.status()["supervisor"]
        self.assertEqual(final["desired"], "stop")
        self.assertFalse(final["running"])
        self.assertIn(read(self.home / "state.json")["phase"], ("stopped", "error", "ready"))

    def test_buttons_drive_the_continuous_run(self):
        """Decision 15: start/pause/stop act on the continuous run beside the
        plan, which extends a used-up budget itself."""
        from ugin import continuous

        home = self.root / "continuous"
        with patch.object(continuous.ContinuousRun, "start",
                          lambda run: {"status": "started", "home": str(run.home)}):
            self.assertEqual(self.call("learning.start"),
                             {"status": "started", "home": str(home.resolve())})
        self.assertEqual(self.app.status()["continuous"]["effective"], "stopped")
        self.call("learning.pause")
        self.assertEqual(read(home / "request.json")["desired"], "pause")
        self.call("learning.stop")
        self.assertEqual(read(home / "request.json")["desired"], "stop")
        self.assertEqual(read(self.home / "request.json")["desired"], "stop")
        # The curriculum runs on its own (./train.sh start) while the continuous run is off: pause reaches it.
        with patch.object(type(self.app.supervisor), "running", return_value=True):
            self.call("learning.pause")
        self.assertEqual(read(self.home / "request.json")["desired"], "pause")
        self.assertEqual(read(home / "request.json")["desired"], "stop")
        # Then "Weiterlernen" starts the continuous run beside it, which does not know it: the next pause reaches both.
        self.call("learning.stop")
        with patch.object(type(self.app.supervisor), "running", return_value=True), \
                patch.object(continuous.ContinuousRun, "running", return_value=True):
            self.call("learning.pause")
        self.assertEqual([read(place / "request.json")["desired"] for place in (self.home, home)], ["pause", "pause"])

    def test_suggestion_comes_from_the_plan_and_accepting_makes_a_wish(self):
        from ugin import topics

        self.assertEqual(self.app.status()["suggestion"]["status"], "keiner")  # no review yet
        report = self.home / "rounds" / "r1" / "report.json"
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps({"candidate": {"domains": {
            "Mathematik": {"nll": 10.3, "exact": 0, "examples": 8},
            "Sprache": {"nll": 9.7, "exact": 0, "examples": 4},
            "Logik": {"nll": 7.9, "exact": 4, "examples": 8}}}}))
        state = read(self.home / "state.json")
        state["rounds"].append({"report": "rounds/r1/report.json"})
        (self.home / "state.json").write_text(json.dumps(state))
        shown = self.app.status()["suggestion"]
        self.assertEqual(shown["domain"], "Mathematik")
        self.assertIn("0 von 8 exakt richtig", shown["reason"])
        answer = self.app.handle(os.getuid(), message(
            "suggestion.decide", {"accept": True, "domain": "Mathematik"}))
        self.assertEqual(answer["status"], "angenommen")
        self.assertIn("Dauertraining starten", answer["message"])  # nothing runs yet
        self.assertIn("Mathematik", [w["name"] for w in topics.status(self.home)["wishes"]])
        self.assertEqual(self.app.status()["suggestion"]["domain"], "Sprache")
        self.assertIn("Aktiver Lernwunsch: Mathematik", self.app.status()["suggestion"]["reason"])
        # A stale click (the box showed another subject) changes nothing.
        stale = self.app.handle(os.getuid(), message(
            "suggestion.decide", {"accept": True, "domain": "Logik"}))
        self.assertEqual(stale["status"], "veraltet")
        self.assertEqual(self.app.handle(os.getuid(), message(
            "suggestion.decide", {"accept": False, "domain": "Sprache"}))["status"], "abgelehnt")
        self.assertEqual(self.app.status()["suggestion"]["domain"], "Logik")
        self.assertEqual([w["name"] for w in topics.status(self.home)["wishes"]], ["Mathematik"])

    def test_start_refused_while_legacy_learner_runs(self):
        class Alive:
            def is_alive(self):
                return True

        self.app.learner.thread = Alive()
        with self.assertRaises(Denied):
            self.call("learning.start")
        self.assertFalse(self.app.supervisor.running())
        self.app.learner.thread = None

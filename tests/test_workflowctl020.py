import fcntl
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ugin.learningplan import initialize
from ugin.trainservice import read, write
from ugin.workflowctl import status, tick

PROJECT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(sys.platform == "linux", "Linux workflow supervisor")
class WorkflowOperatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ugin workflow operator ")
        self.root = Path(self.temp.name)
        self.home = self.root / "learner $(never-execute); untouched"
        self.profile = self.root / "owner-profile.json"
        write(
            self.profile,
            {
                "schema": 1,
                "usd_socket": None,
                "research_learning": False,
                "code": None,
                "architecture": None,
                "distributed": None,
            },
        )
        initialize(self.home, rounds=1, steps=1, workflow=self.profile)

    def tearDown(self):
        self.temp.cleanup()

    def test_status_is_read_only_and_profile_changes_fail_closed(self):
        before = {p: p.read_bytes() for p in self.home.rglob("*") if p.is_file()}
        with patch("ugin.workflowctl.bounded_task") as worker:
            result = status(self.home)
            worker.assert_not_called()
        self.assertTrue(result["enabled"])
        self.assertEqual(result["requested"], "stop")
        self.assertIsNone(result["last_tick"])
        self.assertEqual(
            before, {p: p.read_bytes() for p in self.home.rglob("*") if p.is_file()}
        )
        write(self.home / "workflow/profile.json", {})
        with self.assertRaisesRegex(ValueError, "workflow profile changed"):
            status(self.home)

    def test_tick_refuses_active_supervisor_and_out_of_range_budgets(self):
        with (self.home / "learning.lock").open("a+") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch("ugin.workflowctl.bounded_task") as worker:
                with self.assertRaisesRegex(RuntimeError, "active"):
                    tick(self.home)
                worker.assert_not_called()
        for budget in (0, 301, True, 1.5):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                tick(self.home, budget)

    def test_actual_bounded_tick_preserves_stopped_learning_request(self):
        before = (self.home / "request.json").read_bytes()
        result = tick(self.home, seconds=30)
        self.assertTrue(result["last_tick"]["enabled"])
        self.assertEqual(result["last_tick"]["architectures"], [])
        self.assertEqual((self.home / "request.json").read_bytes(), before)
        self.assertEqual(read(self.home / "state.json")["rounds"], [])
        self.assertEqual(list((self.home / "rounds").iterdir()), [])

    def test_unconfigured_tick_stays_read_only(self):
        disabled = self.root / "disabled"
        initialize(disabled, rounds=1, steps=1)
        with patch("ugin.workflowctl.bounded_task") as worker:
            self.assertFalse(tick(disabled)["enabled"])
            worker.assert_not_called()
        self.assertFalse((disabled / "learning.lock").exists())

    def test_shell_wrapper_quotes_paths_and_never_accepts_without_arguments(self):
        env = dict(
            os.environ,
            UGIN_TRAINING_PYTHON=sys.executable,
            UGIN_LEARNING_HOME=str(self.home),
        )
        completed = subprocess.run(
            ["bash", str(PROJECT / "train.sh"), "workflow-status"],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        self.assertEqual(json.loads(completed.stdout)["home"], str(self.home))
        rejected = subprocess.run(
            ["bash", str(PROJECT / "train.sh"), "architecture-accept"],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(rejected.returncode, 2)
        self.assertIn("--root", rejected.stderr)
        self.assertEqual(read(self.home / "request.json")["desired"], "stop")


if __name__ == "__main__":
    unittest.main()

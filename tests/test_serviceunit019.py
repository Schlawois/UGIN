import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ugin.serviceunit import clean, generate, quote, render, stop_hook


@unittest.skipUnless(sys.platform == "linux", "Linux-only optional user service")
class ServiceUnitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ugin unit ")
        self.root = Path(self.temp.name)
        self.project = self.root / 'project %i "$HOME" \\ special'
        (self.project / "ugin").mkdir(parents=True)
        for name in ("learningplan.py", "serviceunit.py"):
            (self.project / "ugin" / name).write_text("# fixture")
        self.home = self.root / 'learning %h "$USER" \\ data'
        self.home.mkdir()
        config = self.home / "config.json"
        config.write_text('{"context":256}')
        plan = self.home / "plan.json"
        plan.write_text(
            json.dumps(
                {"config_sha256": hashlib.sha256(config.read_bytes()).hexdigest()}
            )
        )
        (self.home / "plan.sha256").write_text(
            hashlib.sha256(plan.read_bytes()).hexdigest()
        )
        (self.home / "request.json").write_text('{"desired":"run"}')
        (self.home / "state.json").write_text('{"phase":"ready","current":null}')
        self.python = self.root / "python %i executable"
        self.python.symlink_to(sys.executable)
        self.output = self.root / "ugin-learning.service"

    def tearDown(self):
        self.temp.cleanup()

    def generate(self):
        with patch("ugin.serviceunit.os.sched_getaffinity", return_value={0, 1, 2, 3}):
            return generate(self.project, self.home, self.python, self.output)

    def test_literal_paths_cgroup_limits_and_no_owner_state_mutation(self):
        before = {p.name: p.read_bytes() for p in self.home.iterdir()}
        report = self.generate()
        unit = self.output.read_text()
        self.assertIn("Environment=" + quote("PYTHONPATH=" + str(self.project)), unit)
        self.assertIn(
            "ExecStart="
            + quote(self.python, command=True)
            + ' "-m" "ugin.jail" "offline" "--" '  # decision 16: jailed learning
            + quote(self.python, command=True)
            + ' "-m" "ugin.learningplan" "run"',
            unit,
        )
        self.assertIn(quote(self.home, command=True), unit)
        self.assertIn("%%i", unit)
        self.assertIn("$$USER", unit)
        self.assertIn("CPUQuota=200%", unit)
        self.assertIn("MemoryHigh=45%", unit)
        self.assertIn("MemoryMax=50%", unit)
        self.assertIn("Restart=on-failure", unit)
        self.assertIn("StartLimitBurst=3", unit)
        self.assertIn("RestartSec=10", unit)
        self.assertIn("KillMode=control-group", unit)
        self.assertNotIn("ExecStartPre", unit)
        self.assertNotIn("/bin/sh", unit)
        self.assertNotIn('"resume"', unit)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.home.iterdir()})
        self.assertFalse(report["training_started"])
        self.assertFalse(report["installed"])
        self.assertFalse(report["enabled"])
        # Preserve the virtual environment's interpreter name instead of dereferencing.
        self.assertIn(quote(self.python, command=True), unit)

    def test_existing_output_and_symlinks_are_never_overwritten(self):
        self.output.write_text("keep")
        with self.assertRaises(FileExistsError):
            self.generate()
        self.assertEqual(self.output.read_text(), "keep")
        self.output.unlink()
        protected = self.root / "existing.txt"
        protected.write_text("untouched")
        self.output.symlink_to(protected)
        with self.assertRaises(FileExistsError):
            self.generate()
        self.assertEqual(protected.read_text(), "untouched")

    def test_invalid_paths_and_limits_are_rejected(self):
        for value in ("/tmp/a\nExecStart=bad", "/tmp/a\r", "/tmp/a\0", "/tmp/a\t"):
            with self.assertRaises(ValueError):
                clean(value)
        for capacity in (True, 0, -1, 4097):
            with self.assertRaises(ValueError):
                render(self.project, self.home, self.python, capacity)
        with self.assertRaises(ValueError):
            generate(self.project, self.home, "/missing/python", self.output)
        unusual_python = self.root / 'python "unusable"'
        unusual_python.symlink_to(sys.executable)
        with self.assertRaises(ValueError):
            generate(self.project, self.home, unusual_python, self.output)
        self.assertFalse(self.output.exists())

    def test_failure_cleanup_preserves_run_pause_and_explicit_stop(self):
        for desired in ("run", "pause", "stop"):
            path = self.home / "request.json"
            path.write_text(json.dumps({"desired": desired}))
            before = path.read_bytes()
            for result in ("exit-code", "signal", "timeout", "oom-kill"):
                report = stop_hook(self.home, service_result=result, wait_seconds=0)
                self.assertFalse(report["owner_request_changed"])
                self.assertEqual(path.read_bytes(), before)

    def test_success_missing_and_unknown_manager_result_stop_without_resume(self):
        for result in ("success", "", "unexpected"):
            (self.home / "request.json").write_text('{"desired":"run"}')
            report = stop_hook(self.home, service_result=result, wait_seconds=0)
            self.assertTrue(report["owner_request_changed"])
            self.assertEqual(
                json.loads((self.home / "request.json").read_text())["desired"], "stop"
            )
        (self.home / "request.json").write_text('{"desired":"run"}')
        with patch.dict(os.environ, {}, clear=True):
            stop_hook(self.home, wait_seconds=0)
        self.assertEqual(
            json.loads((self.home / "request.json").read_text())["desired"], "stop"
        )

    @unittest.skipUnless(shutil.which("systemd-analyze"), "systemd parser unavailable")
    def test_real_systemd_parser_accepts_special_paths_without_execution(self):
        self.generate()
        result = subprocess.run(
            ["systemd-analyze", "verify", "--user", "--man=no", str(self.output)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("Unknown", result.stderr)


if __name__ == "__main__":
    unittest.main()

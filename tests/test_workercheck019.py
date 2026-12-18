import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from ugin.workercheck import _limits, _probe, check


class WorkerCheckTests(unittest.TestCase):
    def test_limits_reject_unbounded_or_ambiguous_requests(self):
        for device, steps, seconds in (
            ("auto", 2, 30),
            ("cpu", True, 30),
            ("cpu", 11, 30),
            ("cpu", 1, 0),
            ("cpu", 1, float("nan")),
            ("cpu", 1, float("inf")),
            ("cpu", 1, True),
        ):
            with (
                self.subTest(device=device, steps=steps, seconds=seconds),
                self.assertRaises(ValueError),
            ):
                _limits(device, steps, seconds)

    def test_timeout_is_failure_and_stops_process_tree(self):
        with tempfile.TemporaryDirectory() as temporary:
            process = Mock()
            process.wait.side_effect = subprocess.TimeoutExpired("probe", 10)
            process.returncode = -9
            with (
                patch(
                    "ugin.workercheck.subprocess.Popen", return_value=process
                ) as popen,
                patch("ugin.workercheck._stop_tree") as stop,
            ):
                report = check(Path(temporary) / "check", max_seconds=10)
            stop.assert_called_once_with(process)
            self.assertFalse(popen.call_args.kwargs["shell"])
            self.assertIsInstance(popen.call_args.args[0], list)
            self.assertEqual(report["status"], "failed")
            self.assertTrue(report["timed_out"])
            self.assertEqual(report["multiple_physical_computers"], "not_tested")
            stored = json.loads((Path(temporary) / "check" / "report.json").read_text())
            self.assertEqual(stored["status"], "failed")

    def test_existing_folder_is_never_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "marker").write_text("keep")
            with self.assertRaises(FileExistsError):
                check(root)
            self.assertEqual((root / "marker").read_text(), "keep")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is optional")
    def test_unavailable_cuda_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch("torch.cuda.is_available", return_value=False):
                report = _probe(Path(temporary), "cuda", 1, 30)
            self.assertEqual(report["status"], "not_tested")
            self.assertEqual(report["training"]["status"], "not_tested")
            self.assertFalse((Path(temporary) / "worker-result.pt").exists())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is optional")
    def test_real_worker_train_cpu_reload_and_resume_with_path_spaces(self):
        with tempfile.TemporaryDirectory(prefix="ugin acceptance ") as temporary:
            root = Path(temporary) / "first run"
            report = check(root, steps=1, max_seconds=120)
            self.assertEqual(report["status"], "passed", report)
            self.assertEqual(report["training"]["status"], "passed")
            self.assertEqual(report["checkpoint_reload"]["step"], 1)
            self.assertEqual(report["resume"]["target_step"], 2)
            self.assertTrue(report["checkpoint_reload"]["weights_changed"])
            self.assertTrue(report["resume"]["weights_changed"])
            self.assertTrue((root / "worker-result.pt").exists())
            self.assertTrue((root / report["resume"]["path"]).exists())
            self.assertEqual(report["network_transport"], "not_tested")
            self.assertEqual(report["usd_authorization"], "not_tested")
            self.assertEqual(report["model_quality"], "not_tested")


if __name__ == "__main__":
    unittest.main()

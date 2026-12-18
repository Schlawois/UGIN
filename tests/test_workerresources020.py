import ctypes
import importlib.util
import json
import signal
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from ugin.resourceguard import ResourceDeferred
from ugin.windowsworkerchild import CPUControl, ExtendedLimits, MemoryStatus, establish
from ugin.workerresources import launch_command, run


class WorkerResourceTests(unittest.TestCase):
    def test_fixed_launch_preserves_literal_arguments_and_has_no_unbounded_fallback(
        self,
    ):
        command = [
            sys.executable,
            "-m",
            "ugin.modeltrain",
            "train",
            "--data",
            "space;$.sqlite",
        ]
        with patch("ugin.workerresources.sys.platform", "linux"):
            linux = launch_command(command, Path("literal control"))
        self.assertEqual(linux[2:5], ["ugin.resourcechild", "--operation", "train"])
        self.assertIn("space;$.sqlite", linux)
        self.assertEqual(linux[-2:], ["--control-dir", "literal control"])
        with patch("ugin.workerresources.sys.platform", "win32"):
            self.assertEqual(
                launch_command(command, "control")[2], "ugin.windowsworkerchild"
            )
        with (
            patch("ugin.workerresources.sys.platform", "unknown"),
            self.assertRaises(RuntimeError),
        ):
            launch_command(command, "control")
        with self.assertRaises(ValueError):
            launch_command([sys.executable, "-c", "arbitrary"], "control")

    def test_native_windows_limits_are_set_before_assignment_and_failure_closes_handles(
        self,
    ):
        api = Mock()
        api.GlobalMemoryStatusEx.side_effect = lambda pointer: self.fill_memory(pointer)
        api.CreateMutexW.return_value = 11
        api.WaitForSingleObject.return_value = 0
        api.CreateJobObjectW.return_value = 12
        api.GetCurrentProcess.return_value = 13
        captured = []

        def set_limit(job, kind, pointer, size):
            kind_type = ExtendedLimits if kind == 9 else CPUControl
            value = ctypes.cast(pointer, ctypes.POINTER(kind_type)).contents
            captured.append(
                (kind, value.basic.flags, value.job_memory)
                if kind == 9
                else (kind, value.flags, value.rate)
            )
            return 1

        api.SetInformationJobObject.side_effect = set_limit
        handles, report = establish(api)
        self.assertEqual(handles, (12, 11))
        self.assertEqual(
            captured, [(9, 0x2200, 4 * 1024**3 - 64 * 1024**2), (15, 5, 5000)]
        )
        self.assertEqual(report["memory_accounting"], "job_committed_memory")
        api.AssignProcessToJobObject.assert_called_once_with(12, 13)
        self.assertLess(
            [c[0] for c in api.mock_calls].index("SetInformationJobObject"),
            [c[0] for c in api.mock_calls].index("AssignProcessToJobObject"),
        )
        api.CloseHandle.assert_not_called()
        api.reset_mock()
        api.SetInformationJobObject.side_effect = None
        api.SetInformationJobObject.return_value = 0
        with self.assertRaisesRegex(OSError, "refused"):
            establish(api)
        api.AssignProcessToJobObject.assert_not_called()
        self.assertEqual(
            [c.args for c in api.CloseHandle.call_args_list], [(12,), (11,)]
        )

    @staticmethod
    def fill_memory(pointer):
        ctypes.cast(pointer, ctypes.POINTER(MemoryStatus)).contents.total = 8 * 1024**3
        return 1

    @unittest.skipUnless(sys.platform == "linux", "Linux monitor")
    def test_rss_excess_and_lost_lease_kill_the_child_and_record_failure(self):
        for reason in ("ram", "lease", "deadline"):
            with (
                self.subTest(reason=reason),
                tempfile.TemporaryDirectory() as temporary,
            ):
                root = Path(temporary)
                child = Mock(pid=123456, returncode=None)
                child.poll.return_value = None
                failed = threading.Event()
                if reason == "lease":
                    failed.set()
                # Decision 14: RAM excess is a deferral (job handed back), no failure.
                expected = {
                    "ram": ResourceDeferred,
                    "lease": PermissionError,
                    "deadline": TimeoutError,
                }[reason]
                with (
                    patch(
                        "ugin.workerresources.hardware",
                        return_value={"ram_bytes": 2 * 1024**3, "cpu_capacity": 1},
                    ),
                    patch(
                        "ugin.workerresources.process_usage",
                        return_value={"rss_bytes": 32 * 1024**2},
                    ),
                    patch(
                        "ugin.workerresources.process_tree_usage",
                        return_value={
                            "rss_bytes": 2 * 1024**3,
                            "cpu_seconds": 0,
                            "pids": [123456],
                        },
                    ),
                    patch("ugin.workerresources.cpu_temperature", return_value=None),
                    patch(
                        "ugin.workerresources.subprocess.Popen", return_value=child
                    ) as spawn,
                    patch("ugin.workerresources.stop_tree") as stop,
                    self.assertRaises(expected),
                ):
                    run(
                        [sys.executable, "-m", "ugin.modeltrain", "train"],
                        root,
                        time.monotonic() + (-1 if reason == "deadline" else 30),
                        failed,
                        "cpu",
                    )
                if reason == "ram":
                    stop.assert_called_once_with(child)
                    self.assertFalse(spawn.call_args.kwargs["shell"])
                    self.assertTrue(spawn.call_args.kwargs["start_new_session"])
                else:
                    stop.assert_not_called()
                    spawn.assert_not_called()
                self.assertEqual(
                    json.loads((root / "resources.json").read_text())["state"],
                    "memory_deferred" if reason == "ram" else "failed",
                )

    @unittest.skipUnless(sys.platform == "linux", "Linux monitor")
    def test_cpu_accounting_freezes_then_resumes_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            child = Mock(pid=123456, returncode=0)
            child.poll.side_effect = [None, None, 0, 0]
            quota = Mock()
            quota.sample.side_effect = [0.05, 0]
            clock = Mock(side_effect=[0, 0, 0.1])
            with (
                patch(
                    "ugin.workerresources.hardware",
                    return_value={"ram_bytes": 2 * 1024**3, "cpu_capacity": 1},
                ),
                patch(
                    "ugin.workerresources.process_usage",
                    return_value={"rss_bytes": 32 * 1024**2},
                ),
                patch(
                    "ugin.workerresources.process_tree_usage",
                    return_value={
                        "rss_bytes": 32 * 1024**2,
                        "cpu_seconds": 1,
                        "pids": [123456],
                    },
                ),
                patch("ugin.workerresources.cpu_temperature", return_value=None),
                patch(
                    "ugin.workerresources.subprocess.Popen", return_value=child
                ) as spawn,
                patch("ugin.workerresources.CPUQuota", return_value=quota),
                patch("ugin.workerresources.time.monotonic", clock),
                patch("ugin.workerresources.os.killpg") as send,
            ):
                run(
                    [sys.executable, "-m", "ugin.modeltrain", "train"],
                    root,
                    30,
                    threading.Event(),
                    "cpu",
                )
            self.assertEqual(
                [call.args for call in send.call_args_list],
                [(123456, signal.SIGSTOP), (123456, signal.SIGCONT)],
            )
            # The frozen trainer must die with the worker: resourcechild sets
            # SIGKILL as parent-death signal; no preexec_fn in a threaded worker.
            self.assertEqual(spawn.call_args.kwargs["env"]["UGIN_DEATH_SIGNAL"], "KILL")
            self.assertNotIn("preexec_fn", spawn.call_args.kwargs)

    @unittest.skipUnless(
        sys.platform == "linux" and importlib.util.find_spec("torch"),
        "Linux/Torch probe",
    )
    def test_real_worker_training_records_enforced_limits(self):
        from ugin.workercheck import check

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "probe"
            report = check(root, steps=1, max_seconds=120)
            self.assertEqual(report["status"], "passed", report)
            reports = list(root.glob("worker-home/workers/*/resources.json"))
            self.assertEqual(len(reports), 1)
            measured = json.loads(reports[0].read_text())
            self.assertEqual(measured["state"], "completed")
            self.assertEqual(measured["cpu_fraction"], 0.5)
            self.assertGreater(measured["peak_rss_bytes"], 0)
            self.assertLess(measured["peak_rss_bytes"], measured["ram_limit_bytes"])
            self.assertEqual(measured["enforcement"], "linux_sampled_process_tree")

    def test_windows_stop_while_waiting_for_compute_needs_no_successful_job_report(
        self,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            child = Mock(pid=123456, returncode=-9)
            child.poll.side_effect = [None, None, 0]
            requested = Mock(side_effect=["run", "stop", "stop"])
            with (
                patch("ugin.workerresources.sys.platform", "win32"),
                patch("ugin.workerresources.subprocess.Popen", return_value=child),
                patch("ugin.workerresources.time.monotonic", side_effect=[0, 1, 17]),
                # The Windows sensor now runs on win32 too; keep it out of the
                # mocked clock and the mocked Popen.
                patch("ugin.workerresources.cpu_temperature", return_value=None),
                patch("ugin.workerresources.stop_tree") as stop,
            ):
                run(
                    [sys.executable, "-m", "ugin.modeltrain", "train"],
                    root,
                    30,
                    threading.Event(),
                    "cpu",
                    desired=requested,
                )
            stop.assert_called_once_with(child)
            report = json.loads((root / "resources.json").read_text())
            self.assertEqual(report["state"], "stopped")
            self.assertTrue(report["forced_stop"])
            self.assertNotIn("native_limits", report)
            self.assertEqual(
                json.loads((root / "control/control.json").read_text())["desired"],
                "stop",
            )


if __name__ == "__main__":
    unittest.main()

"""Owner decision 2026-10-26: thermal pause at 90 degC, resume at 75 degC."""

import importlib.util
import json
import signal
import sys
import tempfile
import threading
import unittest
from itertools import count
from pathlib import Path
from unittest.mock import Mock, patch

from ugin import resourceguard, trainservice, workerresources
from ugin.common import Denied
from ugin.maintenance import validate_manifest

PROJECT = Path(__file__).resolve().parent.parent


class ThermalPolicyTests(unittest.TestCase):
    def test_policy_and_all_training_paths_share_the_thresholds(self):
        policy = json.loads((PROJECT / "config/policy.json").read_text())
        self.assertEqual(policy["version"], 2)
        self.assertEqual(policy["temperature_pause"], resourceguard.THERMAL_PAUSE_C)
        self.assertEqual(policy["temperature_resume"], resourceguard.THERMAL_RESUME_C)
        self.assertEqual((resourceguard.THERMAL_PAUSE_C, resourceguard.THERMAL_RESUME_C), (90, 75))
        self.assertIs(trainservice.THERMAL_PAUSE_C, resourceguard.THERMAL_PAUSE_C)
        self.assertIs(workerresources.THERMAL_PAUSE_C, resourceguard.THERMAL_PAUSE_C)

    def test_change_stays_inside_the_fixed_maintenance_budget(self):
        policy = json.loads((PROJECT / "config/policy.json").read_text())
        previous = dict(policy, version=1, temperature_pause=85)
        validate_manifest("policy.update", policy, previous)
        too_hot = dict(policy, version=3, temperature_pause=96)
        with self.assertRaises(Denied):
            validate_manifest("policy.update", too_hot, policy)
        inverted = dict(policy, version=3, temperature_resume=85, temperature_warn=80)
        with self.assertRaises(Denied):
            validate_manifest("policy.update", inverted, policy)

    def test_legacy_learner_uses_the_policy_value(self):
        from ugin.app import App

        with tempfile.TemporaryDirectory() as folder:
            app = App(Path(folder) / "app")
            try:
                self.assertEqual((app.learner.pause_temp, app.learner.resume_temp), (90, 75))
            finally:
                app.close()


@unittest.skipUnless(sys.platform == "linux", "Linux monitor")
class WorkerThermalHysteresisTests(unittest.TestCase):
    def test_pause_at_90_and_resume_only_at_75(self):
        temperatures = [80.0, 89.0, 90.0, 85.0, 76.0, 75.0, 70.0]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            child = Mock(pid=123456, returncode=0)
            child.poll.side_effect = [None] * len(temperatures) + [0] * 5
            quota = Mock()
            quota.sample.return_value = 0
            clock = count(0, 4)  # every loop iteration reads the sensor again
            controls, seen = [], []
            original = workerresources.write

            def sensor():
                seen.append(temperatures[len(seen)])
                return seen[-1]

            def record(path, value):
                if Path(path).name == "control.json":
                    controls.append((value["desired"], seen[-1] if seen else None))
                return original(path, value)

            with (
                patch("ugin.workerresources.hardware",
                      return_value={"ram_bytes": 2 * 1024**3, "cpu_capacity": 1}),
                patch("ugin.workerresources.process_usage",
                      return_value={"rss_bytes": 32 * 1024**2}),
                patch("ugin.workerresources.process_tree_usage",
                      return_value={"rss_bytes": 32 * 1024**2, "cpu_seconds": 1,
                                    "pids": [123456]}),
                patch("ugin.workerresources.cpu_temperature", sensor),
                patch("ugin.workerresources.subprocess.Popen", return_value=child),
                patch("ugin.workerresources.CPUQuota", return_value=quota),
                patch("ugin.workerresources.time.monotonic", lambda: next(clock)),
                patch("ugin.workerresources.write", record),
                patch("ugin.workerresources.os.killpg") as send,
            ):
                workerresources.run(
                    [sys.executable, "-m", "ugin.modeltrain", "train"],
                    root, 10**6, threading.Event(), "cpu",
                )
        # 80/89 run, 90 pauses, 85 and 76 stay paused, 75 resumes.
        changes = [c for i, c in enumerate(controls) if i == 0 or c[0] != controls[i - 1][0]]
        self.assertEqual(changes[1:], [("pause", 90.0), ("run", 75.0)])
        self.assertEqual(changes[0][0], "run")
        self.assertEqual(
            [call.args[1] for call in send.call_args_list],
            [signal.SIGSTOP, signal.SIGCONT],
        )


SEQUENCE = [80.0, 89.0, 90.0, 85.0, 76.0, 75.0, 70.0]


def sensor_from(values):
    seen = []

    def read():
        seen.append(values[len(seen)] if len(seen) < len(values) else values[-1])
        return seen[-1]

    return read, seen


@unittest.skipUnless(sys.platform == "linux", "Linux monitor")
class BoundedTaskThermalTests(unittest.TestCase):
    """Self-improvement, curriculum pilots and workflows run through bounded_task."""

    def run_task(self, readings):
        from ugin import learningplan

        sensor, seen = sensor_from(readings)
        child = Mock(pid=424242)
        child.poll.side_effect = [None] * len(readings) + [0] * 5
        child.wait.return_value = 0
        quota = Mock()
        quota.sample.return_value = 0
        clock = count(0, 4)
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "task.log"
            with (
                patch("ugin.learningplan.subprocess.Popen", return_value=child),
                patch("ugin.learningplan.process_tree_usage",
                      return_value={"rss_bytes": 1024**2, "cpu_seconds": 1, "pids": [424242]}),
                patch("ugin.learningplan.CPUQuota", return_value=quota),
                patch("ugin.learningplan.time.monotonic", lambda: next(clock)),
                patch("ugin.learningplan.time.sleep"),
                patch("ugin.learningplan.os.kill"),
                patch("ugin.learningplan.os.killpg") as group,
                patch("ugin.trainservice.cpu_temperature", sensor),
            ):
                learningplan.bounded_task("train", ["--device", "cpu"], log, seconds=1000)
            return [c.args[1] for c in group.call_args_list], log.read_text(), seen

    def test_pause_at_90_resume_at_75_with_log_entries(self):
        signals, text, seen = self.run_task(SEQUENCE)
        self.assertEqual(signals, [signal.SIGSTOP, signal.SIGCONT])
        self.assertIn("[ugin thermal] pause at 90.0 degC", text)
        self.assertIn("[ugin thermal] resume at 75.0 degC", text)
        self.assertNotIn("89.0", text)
        self.assertEqual(seen[: len(SEQUENCE)], SEQUENCE)

    def test_missing_sensor_never_pauses(self):
        signals, text, _ = self.run_task([None] * 5)
        self.assertEqual(signals, [])
        self.assertNotIn("[ugin thermal]", text)


@unittest.skipUnless(sys.platform == "linux", "Linux process groups")
class CycleRunnerThermalTests(unittest.TestCase):
    def run_stage(self, readings, returncode=0):
        from ugin import modelcycle

        sensor, seen = sensor_from(readings)
        child = Mock(pid=434343, returncode=returncode)
        child.poll.side_effect = [None] * len(readings) + [returncode] * 5
        clock = count(0, 4)
        group, single = [], []
        with tempfile.TemporaryDirectory() as folder:
            with (
                patch("ugin.modelcycle.subprocess.Popen", return_value=child),
                patch("ugin.modelcycle.time.monotonic", lambda: next(clock)),
                patch("ugin.modelcycle.time.sleep"),
                # The stage spawned a sandboxed worker in its own session.
                patch("ugin.modelcycle.process_tree_usage",
                      return_value={"pids": [434343, 434400]}),
                patch("ugin.modelcycle.os.killpg",
                      side_effect=lambda pid, sig: group.append((sig, seen[-1]))),
                patch("ugin.modelcycle.os.kill",
                      side_effect=lambda pid, sig: single.append((pid, sig, seen[-1]))),
                patch("ugin.trainservice.cpu_temperature", sensor),
            ):
                modelcycle.command(["ugin.modeltrain", "train"], Path(folder) / "log",
                                   Path(folder) / "STOP", 10**6)
        return group, single

    def test_whole_tree_frozen_at_90_and_thawed_at_75(self):
        group, single = self.run_stage(SEQUENCE)
        self.assertEqual(group, [(signal.SIGSTOP, 90.0), (signal.SIGCONT, 75.0)])
        self.assertIn((434400, signal.SIGSTOP, 90.0), single)
        self.assertIn((434400, signal.SIGCONT, 75.0), single)
        self.assertFalse([s for s in single if s[2] == 89.0])

    def test_failure_after_thermal_pause_is_a_stop(self):
        with self.assertRaises(InterruptedError):
            self.run_stage(SEQUENCE, returncode=1)
        with self.assertRaises(RuntimeError):
            self.run_stage([70.0] * 4, returncode=1)


class HoldTests(unittest.TestCase):
    def test_hold_blocks_until_resume_threshold(self):
        sensor, seen = sensor_from([92.0, 88.0, 76.0, 75.0, 60.0])
        clock = count(0, 3)
        guard = resourceguard.ThermalGuard(cpu_sensor=sensor)
        sleeps = []
        waited = guard.hold(clock=lambda: next(clock), sleep=sleeps.append)
        self.assertEqual(seen, [92.0, 88.0, 76.0, 75.0])
        self.assertEqual(len(sleeps), 3)
        self.assertGreater(waited, 0)
        self.assertEqual(guard.pauses, 1)
        cold = resourceguard.ThermalGuard(cpu_sensor=lambda: None)
        self.assertEqual(cold.hold(clock=lambda: 0, sleep=sleeps.append), 0)


@unittest.skipUnless(sys.platform == "linux", "Linux monitor")
class BoundedTaskFailureTests(unittest.TestCase):
    def test_failure_after_thermal_pause_maps_to_stop(self):
        from ugin import learningplan

        for readings, expected in ((SEQUENCE, InterruptedError), ([70.0] * 4, RuntimeError)):
            sensor, _ = sensor_from(readings)
            child = Mock(pid=424242)
            child.poll.side_effect = [None] * len(readings) + [1] * 5
            child.wait.return_value = 1
            quota = Mock()
            quota.sample.return_value = 0
            clock = count(0, 4)
            with tempfile.TemporaryDirectory() as folder, self.subTest(expected=expected):
                with (
                    patch("ugin.learningplan.subprocess.Popen", return_value=child),
                    patch("ugin.learningplan.process_tree_usage",
                          return_value={"rss_bytes": 1024**2, "cpu_seconds": 1,
                                        "pids": [424242]}),
                    patch("ugin.learningplan.CPUQuota", return_value=quota),
                    patch("ugin.learningplan.time.monotonic", lambda: next(clock)),
                    patch("ugin.learningplan.time.sleep"),
                    patch("ugin.learningplan.os.kill"),
                    patch("ugin.learningplan.os.killpg"),
                    patch("ugin.trainservice.cpu_temperature", sensor),
                    self.assertRaises(expected),
                ):
                    learningplan.bounded_task("train", [], Path(folder) / "t.log", seconds=1000)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional training dependency")
class SessionThermalTests(unittest.TestCase):
    def test_in_process_training_waits_while_too_hot(self):
        from ugin.memorydemo import GRAPH, SETTINGS, datasets
        from ugin.memorymanager import TrainingSession

        with tempfile.TemporaryDirectory() as folder:
            data = datasets(Path(folder))
            session = TrainingSession.create(GRAPH, data["logic"], SETTINGS)
            sensor, seen = sensor_from([91.0, 80.0, 74.0, 60.0])
            session.thermal = resourceguard.ThermalGuard(cpu_sensor=sensor, interval=0)
            sleeps = []
            with patch("ugin.resourceguard.time.sleep", sleeps.append):
                session.train_steps(1)
            session.close()
        self.assertEqual(session.step_count, 1)
        self.assertEqual(seen[:3], [91.0, 80.0, 74.0])
        self.assertEqual(len(sleeps), 2)
        self.assertEqual(session.thermal.pauses, 1)

class ReviewFollowUpTests(unittest.TestCase):
    """Final review findings: budgets, owner pause, waiting limit, SIGTERM."""

    def test_stage_budget_ending_during_thermal_pause_is_a_stop(self):
        from ugin import modelcycle

        sensor, _ = sensor_from([95.0] * 10)
        child = Mock(pid=434343, returncode=None)
        child.poll.return_value = None
        child.wait.return_value = 0
        clock = count(0, 4)
        with tempfile.TemporaryDirectory() as folder:
            with (
                patch("ugin.modelcycle.subprocess.Popen", return_value=child),
                patch("ugin.modelcycle.time.monotonic", lambda: next(clock)),
                patch("ugin.modelcycle.time.sleep"),
                patch("ugin.modelcycle.process_tree_usage", return_value={"pids": [434343]}),
                patch("ugin.modelcycle.os.killpg"),
                patch("ugin.modelcycle.os.kill"),
                patch("ugin.trainservice.cpu_temperature", sensor),
                self.assertRaisesRegex(InterruptedError, "budget ended after a thermal pause"),
            ):
                modelcycle.command(["ugin.modeltrain", "train"], Path(folder) / "log",
                                   Path(folder) / "STOP", 20)

    def test_failure_after_owner_pause_is_a_stop_with_exit_code(self):
        from ugin import learningplan

        child = Mock(pid=424242)
        child.poll.side_effect = [None, None, None] + [1] * 5
        child.wait.return_value = 1
        quota = Mock()
        quota.sample.return_value = 0
        clock = count(0, 4)
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            requests = iter(["pause", "run", "run"])
            with (
                patch("ugin.learningplan.subprocess.Popen", return_value=child),
                patch("ugin.learningplan.read", side_effect=lambda path: {"desired": next(requests)}),
                patch("ugin.learningplan.process_tree_usage",
                      return_value={"rss_bytes": 1024**2, "cpu_seconds": 1, "pids": [424242]}),
                patch("ugin.learningplan.CPUQuota", return_value=quota),
                patch("ugin.learningplan.time.monotonic", lambda: next(clock)),
                patch("ugin.learningplan.time.sleep"),
                patch("ugin.learningplan.os.kill"),
                patch("ugin.learningplan.os.killpg"),
                patch("ugin.trainservice.cpu_temperature", return_value=None),
                self.assertRaisesRegex(InterruptedError, "exited with 1 after an owner/thermal pause"),
            ):
                learningplan.bounded_task("train", [], home / "t.log", seconds=1000,
                                          control_home=home)

    def test_hold_gives_up_when_sensors_vanish_during_a_pause(self):
        sensor, _ = sensor_from([95.0, None])
        clock = count(0, 600)
        guard = resourceguard.ThermalGuard(cpu_sensor=sensor)
        with self.assertRaises(InterruptedError):
            guard.hold(clock=lambda: next(clock), sleep=lambda s: None, max_seconds=3600)
        self.assertTrue(guard.paused)  # no reading: the pause stays latched

    def test_sigterm_handler_unwinds_as_a_stop(self):
        from ugin import modelcycle

        seen = {}

        def fake_run(*args, **kwargs):
            handler = signal.getsignal(signal.SIGTERM)
            with self.assertRaisesRegex(InterruptedError, "SIGTERM"):
                handler(signal.SIGTERM, None)
            seen["called"] = True
            return {}

        previous = signal.getsignal(signal.SIGTERM)
        try:
            with (
                patch.object(sys, "argv", ["modelcycle", "run", "--root", "r", "--registry", "g"]),
                patch("ugin.modelcycle.run", fake_run),
                patch("builtins.print"),
            ):
                modelcycle.main()
        finally:
            signal.signal(signal.SIGTERM, previous)
        self.assertTrue(seen["called"])


class TrainerBoundaryThermalTests(unittest.TestCase):
    """Every modeltrain run pauses itself (in-process hubs, workers, checks)."""

    def control(self, readings, commands=None):
        from ugin.traincontrol import TrainingControl

        sensor, seen = sensor_from(readings)
        guard = resourceguard.ThermalGuard(cpu_sensor=sensor, interval=0)
        control = TrainingControl(None, thermal=guard)
        if commands is not None:
            values = iter(commands)
            control.command = lambda: next(values)
        return control, seen

    def test_trainer_checkpoints_then_waits_until_75(self):
        control, seen = self.control([91.0, 85.0, 76.0, 75.0])
        saved = []
        with patch("ugin.traincontrol.time.sleep"):
            stop = control.boundary(7, lambda: saved.append(7) or "ck")
        self.assertFalse(stop)
        self.assertEqual(saved, [7])
        self.assertEqual(seen, [91.0, 85.0, 76.0, 75.0])

    def test_owner_stop_during_thermal_wait_ends_the_run(self):
        control, _ = self.control([95.0] * 5, commands=["run", "run", "stop"])
        with patch("ugin.traincontrol.time.sleep"):
            self.assertTrue(control.boundary(3, lambda: "ck"))

    def test_cool_trainer_never_checkpoints_for_heat(self):
        control, _ = self.control([60.0])
        self.assertFalse(control.boundary(1, lambda: self.fail("no checkpoint")))


class WindowsSensorTests(unittest.TestCase):
    def test_cim_tenths_of_kelvin_are_converted(self):
        from ugin import trainservice

        trainservice._WINDOWS_SENSOR.update(at=None, value=None)
        done = Mock(stdout="3632\n3532\n")
        with patch.object(trainservice.sys, "platform", "win32"), patch.object(
            trainservice.subprocess, "run", return_value=done
        ) as run:
            self.assertAlmostEqual(trainservice.cpu_temperature(), 90.05, places=2)
            trainservice.cpu_temperature()  # cached, no second query
        self.assertEqual(run.call_count, 1)
        trainservice._WINDOWS_SENSOR.update(at=None, value=None)

    def test_missing_cim_reading_is_no_reading(self):
        from ugin import trainservice

        trainservice._WINDOWS_SENSOR.update(at=None, value=None)
        with patch.object(trainservice.sys, "platform", "win32"), patch.object(
            trainservice.subprocess, "run", side_effect=OSError("no powershell")
        ):
            self.assertIsNone(trainservice.cpu_temperature())
        trainservice._WINDOWS_SENSOR.update(at=None, value=None)


if __name__ == "__main__":
    unittest.main()

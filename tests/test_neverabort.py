"""Decision 14: resource limits pause or slow down work, never abort or lose it.

Memory and heat events are classified by supervisor code (exit status 75, the
cgroup's OOM counter, the supervisor's own RSS samples), lead to waiting and
continuing from the last checkpoint, and never count as failed or refuted.
"""

import argparse
import contextlib
import importlib.util
import io
import json
import os
import resource
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from itertools import count
from pathlib import Path
from unittest.mock import Mock, patch

from ugin import resourceguard
from ugin.resourcechild import cgroup_prefix, wait_for_ram
from ugin.resourceguard import (
    ResourceDeferred,
    ScopeMemory,
    ThermalGuard,
    memory_exit,
    parse_memory_events,
    smaller_microbatch,
)

PROJECT = Path(__file__).resolve().parent.parent
TORCH = importlib.util.find_spec("torch") is not None
LINUX = sys.platform == "linux"
CGROUP = LINUX and bool(cgroup_prefix(256 * 1024**2, [0]))
SMOKE = PROJECT / "config/model/smoke.json"


def sensor_from(values):
    values = iter(values)
    last = [None]

    def read():
        last[0] = next(values, last[0])
        return last[0]

    return read


class ClassificationTests(unittest.TestCase):
    def test_deferral_is_a_runtime_error_with_a_fixed_reason(self):
        error = ResourceDeferred("memory_oom")
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(error.reason, "memory_oom")
        with self.assertRaises(ValueError):
            ResourceDeferred("anything")

    def test_memory_events_parser(self):
        events = parse_memory_events("low 0\nhigh 3\nmax 461\noom 13\noom_kill 2\nbroken\n")
        self.assertEqual(events["oom_kill"], 2)
        self.assertEqual(events["high"], 3)
        self.assertNotIn("broken", events)

    def fake_cgroup(self, root, scope_kills, parent_kills=0):
        scope = root / "user.slice/app.slice/run-u7.scope"
        scope.mkdir(parents=True)
        (scope.parent / "memory.events").write_text(f"oom 0\noom_kill {parent_kills}\n")
        if scope_kills is not None:
            (scope / "memory.events").write_text(f"oom 0\noom_kill {scope_kills}\n")
        return scope

    def test_exit_status_and_cgroup_decide_not_the_trainer_text(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scope_dir = self.fake_cgroup(root, 0)
            with patch("ugin.resourceguard._cgroup_of",
                       side_effect=lambda pid: "/own.scope" if pid == "self"
                       else "/user.slice/app.slice/run-u7.scope"):
                scope = ScopeMemory(4242, root=root)
                scope.sample()
                self.assertIsNone(memory_exit(-9, scope))  # a plain kill
                self.assertIsNone(memory_exit(1, scope))  # an ordinary crash
                self.assertEqual(memory_exit(75, scope), "memory_alloc")
                (scope_dir / "memory.events").write_text("oom 1\noom_kill 1\n")
                self.assertEqual(memory_exit(-9, scope), "memory_oom")
                self.assertEqual(memory_exit(137, scope), "memory_oom")
                # Our own kill (owner stop timeout) is never a memory event.
                self.assertIsNone(memory_exit(-9, scope, killed=True))

    def test_vanished_scope_uses_the_parent_counter(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scope_dir = self.fake_cgroup(root, 0, parent_kills=5)
            with patch("ugin.resourceguard._cgroup_of",
                       side_effect=lambda pid: "/own.scope" if pid == "self"
                       else "/user.slice/app.slice/run-u7.scope"):
                scope = ScopeMemory(4242, root=root)
                scope.sample()
            (scope_dir / "memory.events").unlink()  # --collect removed it
            self.assertIsNone(memory_exit(-9, scope))
            (scope_dir.parent / "memory.events").write_text("oom 6\noom_kill 6\n")
            self.assertEqual(memory_exit(-9, scope), "memory_oom")
            self.assertIsNone(memory_exit(-9, scope, killed=True))

    def test_child_still_in_the_supervisor_cgroup_is_not_watched(self):
        with patch("ugin.resourceguard._cgroup_of", return_value="/same.scope"):
            scope = ScopeMemory(4242)
            self.assertEqual(scope.sample(), {})
            self.assertFalse(scope.oom_killed())

    def test_microbatch_fallback_keeps_settings_first_then_halves(self):
        self.assertEqual([smaller_microbatch(4, n) for n in range(5)],
                         [None, None, 2, 1, 1])
        self.assertIsNone(smaller_microbatch(1, 5))

    def test_estimate_grows_with_rows_and_cuda_runtime(self):
        from ugin.modelconfig import configuration

        config = configuration(json.loads(SMOKE.read_text()))
        one = resourceguard.estimate_training_bytes(config, 1)
        self.assertGreater(resourceguard.estimate_training_bytes(config, 4), one)
        self.assertGreater(resourceguard.estimate_training_bytes(config, 1, "cuda"), one)


@unittest.skipUnless(CGROUP, "systemd user scope unavailable")
class RealScopeTests(unittest.TestCase):
    """A real cgroup OOM kill is told apart from our own SIGKILL."""

    def scoped(self, code):
        child = subprocess.Popen(
            cgroup_prefix(128 * 1024**2, [0]) + [sys.executable, "-c", code],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        scope = ScopeMemory(child.pid)
        end = time.monotonic() + 60
        while child.poll() is None and time.monotonic() < end:
            scope.sample()
            time.sleep(0.05)
        return child, scope

    def test_oom_kill_is_memory_and_our_kill_is_not(self):
        child, scope = self.scoped(
            "import time; time.sleep(0.5); b = bytearray(400 * 1024**2); "
            "b[::4096] = b'x' * len(b[::4096])")
        self.assertIn(child.returncode, (-9, 137))
        self.assertEqual(memory_exit(child.returncode, scope), "memory_oom")
        sleeper = subprocess.Popen(
            cgroup_prefix(128 * 1024**2, [0]) + [sys.executable, "-c",
                                                 "import time; time.sleep(30)"])
        watched = ScopeMemory(sleeper.pid)
        end = time.monotonic() + 20
        while watched.scope is None and time.monotonic() < end:
            watched.sample()
            time.sleep(0.05)
        sleeper.kill()
        sleeper.wait()
        self.assertIsNotNone(watched.scope)
        self.assertEqual(watched.events.get("oom_kill"), 0)
        self.assertIsNone(memory_exit(sleeper.returncode, watched, killed=True))


class ThermalWaitTests(unittest.TestCase):
    def test_hold_waits_without_a_time_limit(self):
        guard = ThermalGuard(cpu_sensor=sensor_from([95.0] * 50 + [70.0]))
        clock = count(0, 600)  # 50 readings 10 min apart: far beyond one hour
        waited = guard.hold(clock=lambda: next(clock), sleep=lambda s: None)
        self.assertGreater(waited, 3600)
        self.assertFalse(guard.paused)

    def test_hold_honours_an_owner_stop(self):
        guard = ThermalGuard(cpu_sensor=sensor_from([95.0] * 10))
        stops = iter([False, False, True])
        with self.assertRaisesRegex(InterruptedError, "Owner stop"):
            guard.hold(clock=lambda: 0, sleep=lambda s: None, stop=lambda: next(stops))

    def test_lost_sensors_end_a_latched_pause_as_a_stop(self):
        # Review: without a reading the pause can never end by itself.
        guard = ThermalGuard(cpu_sensor=sensor_from([95.0, None]))
        clock = count(0, 600)
        with self.assertRaisesRegex(InterruptedError, "no reading"):
            guard.hold(clock=lambda: next(clock), sleep=lambda s: None)
        self.assertTrue(guard.paused)

    @unittest.skipUnless(TORCH, "Optional training dependency")
    def test_in_process_session_wait_honours_its_owner_stop(self):
        from ugin.memorydemo import GRAPH, SETTINGS, datasets
        from ugin.memorymanager import TrainingSession

        with tempfile.TemporaryDirectory() as folder:
            session = TrainingSession.create(GRAPH, datasets(Path(folder))["logic"], SETTINGS)
            session.thermal = ThermalGuard(cpu_sensor=sensor_from([95.0] * 10), interval=0)
            session.stop = iter([False, True]).__next__
            with (
                patch("ugin.resourceguard.time.sleep"),
                self.assertRaisesRegex(InterruptedError, "Owner stop"),
            ):
                session.train_steps(1)
            session.close()
        self.assertEqual(session.step_count, 0)

    @unittest.skipUnless(TORCH, "Optional training dependency")
    def test_device_check_reports_a_thermal_wait_instead_of_hanging(self):
        from ugin import devicecheck

        lost = InterruptedError("Thermal sensors gave no reading during a pause")
        with (
            patch.object(ThermalGuard, "hold", side_effect=lost),
            patch.object(devicecheck, "external", return_value={"status": "unavailable"}),
        ):
            report = devicecheck.check()
        self.assertEqual(report["cpu"]["status"], "thermal_wait")
        self.assertFalse(report["cpu"]["training_tested"])

    def test_trainer_thermal_wait_has_no_time_limit(self):
        from ugin.traincontrol import TrainingControl

        guard = ThermalGuard(cpu_sensor=sensor_from([95.0] * 40 + [70.0]), interval=0)
        control = TrainingControl(None, thermal=guard)
        clock = count(0, 1000)
        with (
            patch("ugin.traincontrol.time.sleep"),
            patch("ugin.traincontrol.time.monotonic", lambda: next(clock)),
        ):
            self.assertFalse(control.boundary(5, lambda: "checkpoint"))


class LauncherWaitTests(unittest.TestCase):
    def test_start_waits_for_mem_available_without_busy_polling(self):
        with tempfile.TemporaryDirectory() as folder:
            meminfo = Path(folder) / "meminfo"
            values = iter([100, 200, 900])

            def update():
                meminfo.write_text(f"MemTotal: 1000 kB\nMemAvailable: {next(values)} kB\n")

            update()
            sleeps, log = [], io.StringIO()

            def sleep(seconds):
                sleeps.append(seconds)
                update()

            waited = wait_for_ram(800 * 1024, meminfo, sleep=sleep, stream=log)
        self.assertEqual(len(sleeps), 2)
        self.assertTrue(all(s >= 5 for s in sleeps))
        self.assertEqual(waited, sum(sleeps))
        self.assertIn("[ugin limits] waiting for free RAM", log.getvalue())

    def test_no_wait_when_enough_or_unknown(self):
        sleeps = []
        with tempfile.TemporaryDirectory() as folder:
            meminfo = Path(folder) / "meminfo"
            meminfo.write_text("MemAvailable: 2048 kB\n")
            self.assertEqual(wait_for_ram(1024, meminfo, sleep=sleeps.append), 0)
            self.assertEqual(wait_for_ram(10**12, Path(folder) / "missing",
                                          sleep=sleeps.append), 0)
        self.assertEqual(sleeps, [])
        self.assertEqual(resourceguard.available_ram(Path("/nonexistent/meminfo")), None)

    def test_count_tokens_is_a_fixed_operation(self):
        source = (PROJECT / "ugin/resourcechild.py").read_text()
        self.assertIn('"count-tokens": ["ugin.modeltrain", "count-tokens"]', source)


@unittest.skipUnless(LINUX, "Linux monitor")
class BoundedTaskTests(unittest.TestCase):
    """bounded_task maps memory to ResourceDeferred and stops trainers softly."""

    def run_task(self, rss, poll, code, control=None, seconds=1000, **extra):
        from ugin import learningplan

        child = Mock(pid=424242)
        child.poll.side_effect = poll
        child.wait.return_value = code
        quota = Mock()
        quota.sample.return_value = 0
        clock = count(0, 1)
        with (
            patch("ugin.learningplan.hardware",
                  return_value={"ram_bytes": 2 * 1024**3, "cpu_capacity": 1}),
            patch("ugin.learningplan.process_usage", return_value={"rss_bytes": 32 * 1024**2}),
            patch("ugin.learningplan.subprocess.Popen", return_value=child) as spawn,
            patch("ugin.learningplan.process_tree_usage",
                  return_value={"rss_bytes": rss, "cpu_seconds": 1, "pids": [424242]}),
            patch("ugin.learningplan.CPUQuota", return_value=quota),
            patch("ugin.learningplan.time.monotonic", lambda: next(clock)),
            patch("ugin.learningplan.time.sleep"),
            patch("ugin.learningplan.os.kill"),
            patch("ugin.learningplan.os.killpg"),
            patch("ugin.trainservice.cpu_temperature", return_value=None),
        ):
            with tempfile.TemporaryDirectory() as folder:
                try:
                    learningplan.bounded_task("train", [], Path(folder) / "t.log",
                                              seconds=seconds, trainer_control=control,
                                              **extra)
                finally:
                    self.env = spawn.call_args.kwargs["env"]

    def test_hard_budget_is_a_deferral_not_a_memory_error(self):
        with self.assertRaises(ResourceDeferred) as caught:
            self.run_task(2 * 1024**3, [None] * 3, 0)
        self.assertEqual(caught.exception.reason, "memory_oom")

    def test_allocator_exit_is_a_deferral(self):
        with self.assertRaises(ResourceDeferred) as caught:
            self.run_task(64 * 1024**2, [None, 75, 75], 75, need_bytes=12345)
        self.assertEqual(caught.exception.reason, "memory_alloc")
        self.assertEqual(self.env["UGIN_RESOURCE_NEED_BYTES"], "12345")

    def test_soft_limit_asks_the_trainer_to_checkpoint_and_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            control = Path(folder)
            (control / "control.json").write_text('{"desired": "run"}')
            (control / "trainer.json").write_text('{"state": "stopped", "step": 3}')
            budget = 1024**3 - 64 * 1024**2  # 50 % of 2 GiB minus the margin
            with self.assertRaises(ResourceDeferred) as caught:
                self.run_task(int(budget * 0.95), [None, None, 0, 0], 0, control)
            self.assertEqual(caught.exception.reason, "memory_soft")
            self.assertEqual(json.loads((control / "control.json").read_text()),
                             {"desired": "stop"})
            # A trainer that completed anyway is no deferral.
            (control / "trainer.json").write_text('{"state": "completed", "step": 9}')
            self.run_task(int(budget * 0.95), [None, None, 0, 0], 0, control)

    def test_disarmed_soft_limit_lets_the_trainer_finish(self):
        with tempfile.TemporaryDirectory() as folder:
            control = Path(folder)
            (control / "control.json").write_text('{"desired": "run"}')
            budget = 1024**3 - 64 * 1024**2
            self.run_task(int(budget * 0.95), [None, None, 0, 0], 0, control,
                          soft_limit=False)
            self.assertEqual(json.loads((control / "control.json").read_text()),
                             {"desired": "run"})

    def test_a_planted_log_link_is_not_followed(self):
        from ugin import learningplan

        with tempfile.TemporaryDirectory() as folder:
            victim = Path(folder) / "victim.txt"
            victim.write_text("owner data\n")
            (Path(folder) / "t.log").symlink_to(victim)
            with (
                patch("ugin.learningplan.subprocess.Popen") as spawn,
                self.assertRaises(OSError),
            ):
                learningplan.bounded_task("train", [], Path(folder) / "t.log")
            spawn.assert_not_called()
            self.assertEqual(victim.read_text(), "owner data\n")

    def test_time_budget_end_lets_a_trainer_checkpoint_first(self):
        with tempfile.TemporaryDirectory() as folder:
            control = Path(folder)
            (control / "control.json").write_text('{"desired": "run"}')
            with self.assertRaisesRegex(InterruptedError, "time budget"):
                # Still running when the budget ends, then exits after saving.
                self.run_task(64 * 1024**2, [None] * 4 + [0, 0], 0, control, seconds=2)
            self.assertEqual(json.loads((control / "control.json").read_text()),
                             {"desired": "stop"})
        with self.assertRaisesRegex(InterruptedError, "time budget"):
            self.run_task(64 * 1024**2, [None] * 4, 0, seconds=2)  # no control: at once

    def test_ordinary_failure_stays_a_failure(self):
        with self.assertRaisesRegex(RuntimeError, "Learning task failed"):
            self.run_task(64 * 1024**2, [None, 1, 1], 1)


@unittest.skipUnless(LINUX, "Linux monitor")
class WorkerTests(unittest.TestCase):
    def run_worker(self, rss, poll, returncode, soft_key=None):
        from ugin.workerresources import run

        child = Mock(pid=123456, returncode=returncode)
        child.poll.side_effect = poll
        quota = Mock()
        quota.sample.return_value = 0
        self.root = Path(self.temp.name)
        with (
            patch("ugin.workerresources.hardware",
                  return_value={"ram_bytes": 2 * 1024**3, "cpu_capacity": 1}),
            patch("ugin.workerresources.process_usage",
                  return_value={"rss_bytes": 32 * 1024**2}),
            patch("ugin.workerresources.process_tree_usage",
                  return_value={"rss_bytes": rss, "cpu_seconds": 0, "pids": [123456]}),
            patch("ugin.workerresources.cpu_temperature", return_value=None),
            patch("ugin.workerresources.subprocess.Popen", return_value=child),
            patch("ugin.workerresources.CPUQuota", return_value=quota),
            patch("ugin.workerresources.stop_tree"),
        ):
            run([sys.executable, "-m", "ugin.modeltrain", "train"], self.root,
                time.monotonic() + 30, threading.Event(), "cpu", need_bytes=777,
                soft_key=soft_key)

    def setUp(self):
        from ugin import workerresources

        self.temp = tempfile.TemporaryDirectory()
        workerresources._SOFT_STOPPED.clear()

    def tearDown(self):
        self.temp.cleanup()

    def report(self):
        return json.loads((self.root / "resources.json").read_text())

    def test_allocator_exit_hands_the_job_back(self):
        with self.assertRaises(ResourceDeferred) as caught:
            self.run_worker(64 * 1024**2, [None, 75, 75], 75)
        self.assertEqual(caught.exception.reason, "memory_alloc")
        self.assertEqual(self.report()["state"], "memory_deferred")

    def test_soft_limit_stops_cooperatively(self):
        budget = 1024**3 - 64 * 1024**2
        with self.assertRaises(ResourceDeferred) as caught:
            self.run_worker(int(budget * 0.95), [None, 0, 0], 0, soft_key="job")
        self.assertEqual(caught.exception.reason, "memory_soft")
        self.assertEqual(json.loads((self.root / "control/control.json").read_text()),
                         {"desired": "stop"})
        self.assertEqual(self.report()["reason"], "memory_soft")

    def test_soft_limit_is_a_one_time_warning(self):
        # Review: a steady state between 88 % and 100 % fits; the next attempt
        # of the same job runs with only the hard limit and completes.
        budget = 1024**3 - 64 * 1024**2
        with self.assertRaises(ResourceDeferred):
            self.run_worker(int(budget * 0.95), [None, 0, 0], 0, soft_key="job")
        self.temp.cleanup()
        self.temp = tempfile.TemporaryDirectory()
        self.run_worker(int(budget * 0.95), [None, None, 0, 0], 0, soft_key="job")
        self.assertEqual(self.report()["state"], "completed")
        self.assertNotIn("soft_memory_stop", self.report())
        self.temp.cleanup()
        self.temp = tempfile.TemporaryDirectory()
        with self.assertRaises(ResourceDeferred):  # armed again after a clean run
            self.run_worker(int(budget * 0.95), [None, 0, 0], 0, soft_key="job")

    def test_without_streaming_only_the_hard_limit_applies(self):
        # Nothing was uploaded, so a soft stop would only lose the run.
        budget = 1024**3 - 64 * 1024**2
        self.run_worker(int(budget * 0.95), [None, None, 0, 0], 0)
        self.assertEqual(self.report()["state"], "completed")

    def test_crash_is_still_a_failure(self):
        with self.assertRaisesRegex(RuntimeError, "Training failed"):
            self.run_worker(64 * 1024**2, [None, 1, 1], 1)
        self.assertEqual(self.report()["state"], "failed")


@unittest.skipUnless(LINUX, "Linux worker")
class WorkOnceReleaseTests(unittest.TestCase):
    def test_memory_deferral_releases_also_without_streaming(self):
        from ugin import modelnet
        from ugin.modeldata import file_digest

        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "source.sqlite"
            data.write_bytes(b"data")
            spec = {"id": "a" * 32, "data_sha256": file_digest(data),
                    "config": json.loads(SMOKE.read_text()), "steps": 4, "batch": 1,
                    "accumulate": 1, "lease": "lease"}
            routes = []

            class Client:
                def request(self, route, method="POST", lease=None, download=None, **_):
                    routes.append(route.rsplit("/", 1)[-1])
                    if route == "/claim":
                        return spec
                    if download is not None:
                        Path(download).write_bytes(data.read_bytes())
                    return {"desired": "run"}

            with (
                patch("ugin.workerresources.run",
                      side_effect=ResourceDeferred("memory_oom")) as bounded,
                self.assertRaises(ResourceDeferred),
            ):
                modelnet.work_once(Path(folder) / "home", Client(), max_seconds=60)
        self.assertIn("release", routes)
        self.assertNotIn("fail", routes)
        self.assertIsNone(bounded.call_args.kwargs["soft_key"])  # not streaming


@unittest.skipUnless(LINUX, "Linux supervisor")
class LearningPlanWaitTests(unittest.TestCase):
    def setUp(self):
        from ugin import learningplan

        self.lp = learningplan
        self.temp = tempfile.TemporaryDirectory()
        config = Path(self.temp.name) / "config.json"
        config.write_text(json.dumps({"width": 16, "layers": 1, "heads": 2, "context": 192,
                                      "expansion": 3, "checkpoint_blocks": False}))
        self.home = Path(self.temp.name) / "learning"
        learningplan.initialize(self.home, rounds=1, steps=2, max_level=1, config=config,
                                strategy_mode="adaptive")
        learningplan.command(self.home, "run")

    def tearDown(self):
        self.temp.cleanup()

    def test_memory_deferral_waits_then_continues_the_same_round(self):
        seen = []

        def fake_training(folder, max_seconds):
            state = json.loads((self.home / "state.json").read_text())
            seen.append((state["current"], state.get("phase"), state.get("memory_deferral")))
            if len(seen) == 1:
                raise ResourceDeferred("memory_oom", "trainer killed at the RAM budget")
            return {"state": "stopped"}

        sleeps = []
        with (
            patch.object(self.lp, "run_training", fake_training),
            patch.object(self.lp, "MEMORY_BACKOFF_SECONDS", (0, 0)),
            patch.object(self.lp.time, "sleep", sleeps.append),
        ):
            result = self.lp.run(self.home, max_seconds=600)
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0][0], seen[1][0])  # the same round, not a new one
        self.assertEqual(seen[1][2]["reason"], "memory_oom")
        self.assertEqual(result["phase"], "stopped")
        self.assertNotIn("error", result)
        self.assertEqual(len(list((self.home / "rounds").iterdir())), 1)

    def test_owner_stop_ends_the_wait_and_pause_holds_it(self):
        phases = []
        requests = iter(["pause", "pause", "stop"])
        real_read = self.lp.read

        def read(path):
            if Path(path).name == "request.json" and phases:
                return {"desired": next(requests)}
            return real_read(path)

        def fake_training(folder, max_seconds):
            phases.append("trained")
            raise ResourceDeferred("memory_alloc")

        def sleep(seconds):
            phases.append(json.loads((self.home / "state.json").read_text())["phase"])

        with (
            patch.object(self.lp, "run_training", fake_training),
            patch.object(self.lp, "read", read),
            patch.object(self.lp.time, "sleep", sleep),
        ):
            result = self.lp.run(self.home, max_seconds=600)
        self.assertEqual(phases, ["trained", "paused", "paused"])
        self.assertEqual(result["phase"], "stopped")
        self.assertIn("waiting for free RAM", result["stop_reason"])


class SelfImproveResourceTests(unittest.TestCase):
    def setUp(self):
        from ugin import selfimprove as si

        self.si = si
        self.temp = tempfile.TemporaryDirectory()
        self.home = Path(self.temp.name) / "si"
        si.initialize(self.home, level=1, steps=10, seeds=(1, 2), confirm_seeds=(3, 4))
        self.folder = self.home / "cycles" / "c0001" / "candidates" / "x" / "seed-1"
        self.calls = []

    def tearDown(self):
        self.temp.cleanup()

    def bounded(self, home, operation, args, log, seconds, writable):
        args = [str(a) for a in args]
        self.calls.append((operation, args))
        raise ResourceDeferred("memory_oom", "killed at the RAM budget")

    def attempt(self):
        with patch.object(self.si, "_bounded", self.bounded):
            return self.si.train_and_evaluate(
                self.home, self.folder, self.si.DEFAULT_PROCEDURE, 1, ("validation",),
                time.monotonic() + 60)

    def test_memory_limit_is_neither_cached_nor_a_failure(self):
        with self.assertRaises(self.si.ResourceLimited) as caught:
            self.attempt()
        self.assertIsInstance(caught.exception, self.si.Stopped)
        self.assertFalse((self.folder / "result.json").exists())
        args = self.calls[0][1]
        self.assertEqual(args[args.index("--checkpoint-seconds") + 1], "300")
        self.assertEqual(Path(args[args.index("--control-dir") + 1]), self.folder)
        self.assertEqual(json.loads((self.folder / "control.json").read_text()),
                         {"desired": "run"})
        self.assertNotIn("--microbatch", args)  # first retry: the same settings
        with self.assertRaises(self.si.ResourceLimited):
            self.attempt()
        self.assertNotIn("--microbatch", self.calls[1][1])
        with self.assertRaises(self.si.ResourceLimited):
            self.attempt()
        args = self.calls[2][1]
        self.assertEqual(args[args.index("--microbatch") + 1], "2")  # smaller steps

    def test_one_row_steps_that_still_do_not_fit_are_limited_not_refuted(self):
        self.folder.mkdir(parents=True)
        (self.folder / "resource.json").write_text(json.dumps(
            {"train_memory_deferrals": 3, "at_one_row": 2}))
        result = self.attempt()
        self.assertTrue(result["resource_limited"])
        self.assertIn("1", self.calls[0][1][self.calls[0][1].index("--microbatch") + 1])
        self.assertEqual(self.attempt(), result)  # reused within this cycle
        record = {"event": "experiment", "parent_id": "p", "candidate_id": "c",
                  "accepted": False, "failed": True, "failures": [result["failed"]],
                  "resource_limited": True}
        self.assertTrue(self.si._resource_failure(record))

    def test_legacy_memory_failures_are_retried_and_not_refuted(self):
        self.folder.mkdir(parents=True)
        (self.folder / "result.json").write_text(json.dumps(
            {"seed": 1, "evaluations": {}, "failed": "MemoryError: Curriculum task exceeded"}))
        with self.assertRaises(self.si.ResourceLimited):
            self.attempt()
        self.assertTrue(list(self.folder.glob("resource-failed-*.json")))
        diagnosis = {"findings": [{"weakness": "underfitting", "evidence": "x"}]}
        proposals = self.si.propose(diagnosis, self.si.DEFAULT_PROCEDURE, [])
        parent = self.si.procedure_id(self.si.DEFAULT_PROCEDURE)
        first = proposals[0]
        history = [{"event": "experiment", "kind": first["kind"], "parent_id": parent,
                    "candidate_id": first["candidate_id"], "accepted": False,
                    "failed": True, "failures": ["MemoryError: busy machine"]}]
        again = self.si.propose(diagnosis, self.si.DEFAULT_PROCEDURE, history)
        self.assertIn(first["candidate_id"], [p["candidate_id"] for p in again])
        history[0]["failures"] = ["RuntimeError: crashed"]
        again = self.si.propose(diagnosis, self.si.DEFAULT_PROCEDURE, history)
        self.assertNotIn(first["candidate_id"], [p["candidate_id"] for p in again])

    def test_cycle_stops_resource_limited_and_resumes(self):
        def limited(*args, **kwargs):
            raise self.si.ResourceLimited("waiting for RAM", "memory_soft")

        with patch.object(self.si, "train_and_evaluate", limited):
            log = self.si.run_cycle(self.home, max_seconds=600)
        self.assertEqual(log["resource_limited"], "memory_soft")
        self.assertNotIn("finished", log)
        self.assertFalse([r for r in self.si.knowledge(self.home)
                          if r.get("event") == "experiment"])
        self.assertEqual(self.si.champion(self.home)["version"], 0)


class SeedFolderTrustTests(unittest.TestCase):
    """Review: the sandboxed child can write its seed folder, so the supervisor
    never follows a link it planted there, nor trusts results it wrote."""

    def setUp(self):
        from ugin import selfimprove as si

        self.si = si
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.home = root / "si"
        si.initialize(self.home, level=1, steps=10, seeds=(1, 2), confirm_seeds=(3, 4))
        self.folder = self.home / "cycles" / "c0001" / "candidates" / "x" / "seed-1"
        self.folder.mkdir(parents=True)
        self.outside = root / "outside"
        self.outside.mkdir()
        self.victim = self.outside / "victim.txt"
        self.victim.write_text("owner data\n")

    def tearDown(self):
        self.temp.cleanup()

    def test_interrupt_never_writes_through_a_planted_link(self):
        run, earlier = self.folder / "run", self.folder / "stick-metrics.jsonl"
        run.mkdir()
        earlier.write_text("payload\n")
        (run / "prefix.jsonl").symlink_to(self.victim)  # the reviewer's reproduction
        self.si._interrupt(self.folder, run, earlier, self.folder / "stick.json")
        self.assertEqual(self.victim.read_text(), "owner data\n")
        kept = next(self.folder.glob("interrupted-*")) / "prefix.jsonl"
        self.assertFalse(kept.is_symlink())
        self.assertEqual(kept.read_text(), "payload\n")
        # A run that is itself a link (to a directory outside) is dropped.
        run.symlink_to(self.outside)
        self.si._interrupt(self.folder, run, earlier, self.folder / "stick.json")
        self.assertFalse(run.is_symlink() or run.exists())
        self.assertEqual(sorted(p.name for p in self.outside.iterdir()), ["victim.txt"])
        # A planted source link is not read either.
        run.mkdir()
        earlier.unlink()
        earlier.symlink_to(self.victim)
        self.si._interrupt(self.folder, run, earlier, self.folder / "stick.json")
        self.assertFalse(earlier.is_symlink())
        self.assertFalse(any((p / "prefix.jsonl").exists() and p.name != kept.parent.name
                             for p in self.folder.glob("interrupted-*")))

    def test_resume_point_ignores_links_and_fifos(self):
        line = json.dumps({"step": 1, "train_nll": 1.0, "gradient_norm": 0.5}) + "\n"
        self.victim.write_text(line)
        (self.outside / "step-000000001.pt").write_bytes(b"x")
        linked = self.folder / "interrupted-1"
        linked.symlink_to(self.outside)  # a whole run directory link
        fifo = self.folder / "interrupted-2"
        fifo.mkdir()
        os.mkfifo(fifo / "metrics.jsonl")  # would block a plain read
        (fifo / "step-000000001.pt").write_bytes(b"x")
        files = self.folder / "interrupted-3"
        files.mkdir()
        (files / "metrics.jsonl").symlink_to(self.victim)
        (files / "step-000000001.pt").write_bytes(b"x")
        self.assertIsNone(self.si._resume_point(self.folder, 10))
        self.assertFalse(linked.exists() or linked.is_symlink())
        self.assertTrue(self.victim.exists())

    def test_child_written_files_are_neither_followed_nor_trusted(self):
        def child(home, operation, args, log, seconds, writable):
            folder = Path(writable)
            (folder / "stick-metrics.jsonl").symlink_to(self.victim)
            (folder / "train.log").unlink(missing_ok=True)
            (folder / "train.log").symlink_to(self.victim)
            (folder / "eval-validation.json").write_text(json.dumps(
                {"nll": 0.0, "exact": 1.0, "examples": 1, "domains": {}}))
            (folder / "result.json").write_text(json.dumps(
                {"seed": 1, "evaluations": {"validation": {"nll": 0.0}}}))
            raise ResourceDeferred("memory_alloc")

        def attempt(bounded):
            with patch.object(self.si, "_bounded", bounded):
                return self.si.train_and_evaluate(
                    self.home, self.folder, self.si.DEFAULT_PROCEDURE, 1, ("validation",),
                    time.monotonic() + 60)

        with self.assertRaises(self.si.ResourceLimited):
            attempt(child)
        self.assertFalse((self.folder / "result.json").exists())  # forged: removed
        self.assertFalse((self.folder / "eval-validation.json").exists())
        seen = []

        def second(home, operation, args, log, seconds, writable):
            seen.append([(p.name, p.is_symlink()) for p in Path(writable).iterdir()])
            raise ResourceDeferred("memory_oom")

        with self.assertRaises(self.si.ResourceLimited):
            attempt(second)
        self.assertFalse([name for name, link in seen[0] if link])
        self.assertEqual(self.victim.read_text(), "owner data\n")

    def test_soft_stop_is_not_requested_twice_in_a_row(self):
        calls = []

        def bounded_task(*args, **kwargs):
            calls.append(kwargs.get("soft_limit"))

        args = ["--control-dir", self.folder]
        with patch("ugin.learningplan.bounded_task", bounded_task):
            self.si._bounded(self.home, "train", args, self.folder / "t.log", 60, self.folder)
            (self.folder / "resource.json").write_text('{"last_reason": "memory_soft"}')
            self.si._bounded(self.home, "train", args, self.folder / "t.log", 60, self.folder)
            (self.folder / "resource.json").write_text('{"last_reason": "memory_oom"}')
            self.si._bounded(self.home, "train", args, self.folder / "t.log", 60, self.folder)
        self.assertEqual(calls, [True, False, True])


def train_args(**values):
    defaults = dict(
        config=str(SMOKE), device="cpu", precision="float32", steps=3, batch=4,
        accumulate=2, lr=0.001, warmup=1, seed=11, eval_every=3, eval_limit=4,
        control_dir=None, focus_domain=None, checkpoint_seconds=0, resume=None,
        initialize=None, initialize_bundle=None, microbatch=None)
    return argparse.Namespace(**(defaults | values))


@unittest.skipUnless(TORCH, "Optional training dependency")
class TrainerTests(unittest.TestCase):
    def setUp(self):
        from ugin.modeldata import prepare

        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "data.sqlite"
        prepare(PROJECT / "config/model/demo.jsonl", self.data, 128)

    def tearDown(self):
        self.temp.cleanup()

    def test_draw_order_is_unchanged(self):
        import torch

        from ugin.modeltrain import draw_indices

        def old(generator, size, batch, accumulate, focus):  # the code before 0.22
            indices = torch.randint(size, (batch * accumulate,), generator=generator).tolist()
            if focus:
                count = (len(indices) // 2 if len(indices) > 1
                         else int(torch.randint(2, (1,), generator=generator).item()))
                picks = torch.randint(len(focus), (count,), generator=generator).tolist()
                indices[:count] = [focus[i] for i in picks]
                order = torch.randperm(len(indices), generator=generator).tolist()
                indices = [indices[i] for i in order]
            return indices

        for batch, accumulate, focus in ((4, 2, []), (1, 1, [3, 5]), (3, 1, [7, 8, 9])):
            a, b = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
            for _ in range(4):
                self.assertEqual(draw_indices(a, 40, batch, accumulate, focus),
                                 old(b, 40, batch, accumulate, focus))
            self.assertTrue(torch.equal(a.get_state(), b.get_state()))

    def test_microbatch_is_equivalent_and_tokens_match_the_replay(self):
        import torch

        from ugin.modeldata import Dataset
        from ugin.modeltrain import count_tokens, train

        domain = Dataset(self.data, "train", 128)
        try:
            focus = domain.db.execute(
                "SELECT domain FROM samples WHERE split='train' LIMIT 1").fetchone()[0]
        finally:
            domain.close()
        for focus_domain in (None, focus):
            runs = {}
            for microbatch in (None, 2, 1):
                output = self.root / f"run-{focus_domain}-{microbatch}"
                with contextlib.redirect_stdout(io.StringIO()):
                    train(train_args(data=str(self.data), output=str(output),
                                     microbatch=microbatch, focus_domain=focus_domain))
                state = torch.load(output / "step-000000003.pt", weights_only=True)
                metrics = [json.loads(x) for x in
                           (output / "metrics.jsonl").read_text().splitlines()]
                run_info = json.loads((output / "run.json").read_text())
                runs[microbatch] = (state, metrics, run_info)
            full, metrics, info = runs[None]
            self.assertEqual(info["execution"], {"microbatch": 4})
            self.assertEqual(runs[1][2]["execution"], {"microbatch": 1})
            self.assertNotIn("microbatch", full["settings"])  # checkpoints unchanged
            for microbatch in (2, 1):
                state, other, _ = runs[microbatch]
                self.assertTrue(torch.equal(state["sampler_rng"], full["sampler_rng"]))
                self.assertEqual(state["settings"], full["settings"])
                for name, value in full["model"].items():
                    self.assertTrue(torch.allclose(state["model"][name], value,
                                                   atol=1e-6, rtol=1e-4), name)
                self.assertEqual([m["tokens"] for m in other], [m["tokens"] for m in metrics])
            replay = count_tokens(self.data, 128, 3, 4, 2, 11, focus_domain)
            self.assertEqual(replay["tokens"], sum(m["tokens"] for m in metrics))
            self.assertEqual(replay["target_tokens"],
                             sum(m["target_tokens"] for m in metrics))
            self.assertGreater(replay["tokens"], replay["target_tokens"])

    def test_count_tokens_cli(self):
        from ugin.modeltrain import count_tokens

        done = subprocess.run(
            [sys.executable, "-m", "ugin.modeltrain", "count-tokens", "--data",
             str(self.data), "--context", "128", "--steps", "2", "--batch", "2",
             "--accumulate", "1", "--seed", "3"],
            cwd=PROJECT, capture_output=True, text=True, timeout=120,
            env=os.environ | {"PYTHONPATH": str(PROJECT)})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(done.stdout), count_tokens(self.data, 128, 2, 2, 1, 3))

    def test_allocator_errors_exit_75_with_a_marker(self):
        from ugin import modeltrain

        output = self.root / "out"
        output.mkdir()
        argv = ["modeltrain", "train", "--data", str(self.data), "--config", str(SMOKE),
                "--output", str(output), "--steps", "1"]
        for error in (MemoryError(),
                      RuntimeError("DefaultCPUAllocator: can't allocate memory: 9 bytes")):
            with (
                patch.object(sys, "argv", argv),
                patch.object(modeltrain, "run_command", side_effect=error),
                patch("sys.stderr", io.StringIO()) as stderr,
                self.assertRaises(SystemExit) as caught,
            ):
                modeltrain.main()
            self.assertEqual(caught.exception.code, 75)
            self.assertIn("[ugin limits] memory exhausted", stderr.getvalue())
            marker = json.loads((output / "memory-exhausted.json").read_text())
            self.assertEqual(marker["state"], "memory_exhausted")
        with (
            patch.object(sys, "argv", argv),
            patch.object(modeltrain, "run_command", side_effect=RuntimeError("bug")),
            self.assertRaisesRegex(RuntimeError, "bug"),
        ):
            modeltrain.main()

    @unittest.skipUnless(LINUX, "address-space limit")
    def test_real_allocation_failure_exits_75(self):
        import torch

        if (Path(torch.__file__).parent / "lib/libtorch_cuda.so").is_file():
            self.skipTest("a CUDA runtime cannot run under an address-space limit")
        config = self.root / "big.json"
        config.write_text(json.dumps({"width": 2048, "layers": 2, "heads": 8, "context": 128,
                                      "expansion": 3, "checkpoint_blocks": False}))
        limit = 1024**3

        def cap():
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

        done = subprocess.run(
            [sys.executable, "-m", "ugin.modeltrain", "train", "--data", str(self.data),
             "--config", str(config), "--output", str(self.root / "big"), "--steps", "1"],
            cwd=PROJECT, capture_output=True, text=True, timeout=300, preexec_fn=cap,
            env=os.environ | {"PYTHONPATH": str(PROJECT), "OMP_NUM_THREADS": "1"})
        self.assertEqual(done.returncode, 75, done.stderr[-2000:])
        self.assertIn("memory exhausted", done.stderr)


@unittest.skipUnless(TORCH and LINUX, "Linux training service with optional Torch")
class TrainServiceDeferralTests(unittest.TestCase):
    """Real trainer: a memory exit is retried from the checkpoint, never a failure."""

    def setUp(self):
        from ugin.modeldata import prepare
        from ugin.trainservice import command, initialize

        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        prepare(PROJECT / "config/model/demo.jsonl", root / "data.sqlite", 128)
        self.home = root / "service"
        initialize(self.home, SMOKE, root / "data.sqlite", steps=4, batch=2, eval_every=2)
        command(self.home, "run")

    def tearDown(self):
        self.temp.cleanup()

    def run_service(self, fraction, every=False):
        from ugin import trainservice

        budget = int(resourceguard.hardware()["ram_bytes"] * 0.5) - 64 * 1024**2
        first = {}
        real = trainservice.process_tree_usage

        def usage(pid):
            measured = real(pid)
            if every or first.setdefault("pid", pid) == pid:  # first attempt only
                measured["rss_bytes"] = int(budget * fraction)
            return measured

        with (
            patch.object(trainservice, "process_usage",
                         return_value={"rss_bytes": 32 * 1024**2}),
            patch.object(trainservice, "process_tree_usage", usage),
            patch.object(trainservice, "MEMORY_BACKOFF_SECONDS", (0.5, 0.5)),
        ):
            # retries=0: one counted failure would end the run with an error.
            return trainservice.run(self.home, max_seconds=300, retries=0)

    def test_soft_limit_checkpoints_stops_and_continues(self):
        state = self.run_service(0.95)
        self.assertEqual((state["state"], state["step"]), ("completed", 4))
        attempts = sorted((self.home / "attempts").iterdir(), key=lambda p: p.stat().st_mtime)
        self.assertEqual(len(attempts), 2)
        self.assertTrue(list(attempts[0].glob("step-*.pt")))  # cooperative checkpoint
        log = (self.home / "trainer.log").read_text(errors="replace")
        self.assertIn("memory deferral (memory_soft", log)
        resumed = json.loads((attempts[1] / "run.json").read_text())["resume"]
        self.assertTrue(resumed.startswith(str(attempts[0])))

    def test_steady_state_above_the_soft_limit_still_completes(self):
        # Review: the soft stop is a one-time warning, not a standing ceiling.
        state = self.run_service(0.95, every=True)
        self.assertEqual((state["state"], state["step"]), ("completed", 4))
        log = (self.home / "trainer.log").read_text(errors="replace")
        self.assertEqual(log.count("memory deferral ("), 1)
        self.assertEqual(len(list((self.home / "attempts").iterdir())), 2)

    def test_hard_limit_kill_is_retried_not_counted(self):
        state = self.run_service(1.5)
        self.assertEqual((state["state"], state["step"]), ("completed", 4))
        log = (self.home / "trainer.log").read_text(errors="replace")
        self.assertIn("memory deferral (memory_oom", log)


@unittest.skipUnless(TORCH and LINUX, "Linux sandbox with optional Torch")
class SelfImproveLocalResumeTests(unittest.TestCase):
    """An interrupted local run continues from its newest complete checkpoint
    and ends exactly like the uninterrupted run (real tiny training)."""

    def test_resume_equals_uninterrupted(self):
        import torch

        from ugin import selfimprove as si

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "si"
            si.initialize(home, level=1, steps=12, seeds=(1, 2), confirm_seeds=(3, 4))
            deadline = time.monotonic() + 900
            whole = si.train_and_evaluate(home, home / "whole", si.DEFAULT_PROCEDURE, 1,
                                          ("validation",), deadline)
            self.assertNotIn("failed", whole)
            real = si._bounded

            def interrupted(home_, operation, args, log, seconds, writable):
                args = [str(a) for a in args]
                args[args.index("--checkpoint-seconds") + 1] = "1e-9"  # every step
                real(home_, operation, args, log, seconds, writable)
                run = Path(args[args.index("--output") + 1])
                # As if killed after step 9: no final checkpoint, a torn line,
                # and a checkpoint (10) whose curve lines never reached disk.
                for path in run.glob("step-*.pt"):
                    if int(path.stem[5:]) not in (7, 10):
                        path.unlink()
                lines = (run / "metrics.jsonl").read_text().splitlines()[:9]
                (run / "metrics.jsonl").write_text("\n".join(lines) + '\n{"step": 10, "tr')
                raise InterruptedError("simulated kill")

            folder = home / "split"
            with patch.object(si, "_bounded", interrupted), self.assertRaises(si.Stopped):
                si.train_and_evaluate(home, folder, si.DEFAULT_PROCEDURE, 1,
                                      ("validation",), deadline)
            self.assertFalse((folder / "result.json").exists())
            resumed = si.train_and_evaluate(home, folder, si.DEFAULT_PROCEDURE, 1,
                                            ("validation",), deadline)
            self.assertEqual(resumed["resumed_at_step"], 7)
            self.assertEqual(resumed["curve"], whole["curve"])
            self.assertEqual(resumed["evaluations"], whole["evaluations"])
            a = torch.load(home / whole["checkpoint"], weights_only=True)
            b = torch.load(home / resumed["checkpoint"], weights_only=True)
            for name, value in a["model"].items():
                self.assertTrue(torch.equal(b["model"][name], value), name)
            self.assertTrue(torch.equal(a["sampler_rng"], b["sampler_rng"]))


if __name__ == "__main__":
    unittest.main()

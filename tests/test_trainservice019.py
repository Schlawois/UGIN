import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from ugin.resourceguard import CPUQuota, hardware
from ugin.trainservice import command, initialize, latest, plan_at

PROJECT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(
    sys.platform == "linux" and importlib.util.find_spec("torch"),
    "Linux training service with optional Torch",
)
class TrainingServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        from ugin.modeldata import prepare

        self.data = self.root / "data.sqlite"
        prepare(PROJECT / "config/model/demo.jsonl", self.data, 128)
        self.home = self.root / "service"
        initialize(
            self.home,
            PROJECT / "config/model/smoke.json",
            self.data,
            steps=4,
            batch=1,
            eval_every=2,
        )
        self.processes = []

    def tearDown(self):
        command(self.home, "stop")
        for process in self.processes:
            if process.poll() is None:
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        self.temp.cleanup()

    def start(self):
        log = (self.root / ("service-" + str(len(self.processes)) + ".log")).open("wb")
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "ugin.trainservice",
                "run",
                "--home",
                str(self.home),
                "--max-seconds",
                "60",
            ],
            cwd=PROJECT,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log.close()
        self.processes.append(process)
        return process

    def until(self, predicate, seconds=40):
        end = time.monotonic() + seconds
        state = {}
        while time.monotonic() < end:
            state = json.loads((self.home / "state.json").read_text())
            if predicate(state):
                return state
            if state.get("state") == "error":
                self.fail(str(state) + "\n" + (self.home / "trainer.log").read_text())
            time.sleep(0.05)
        self.fail("Service timeout: " + str(state))

    def test_pause_checkpoint_stop_restart_and_real_completion(self):
        command(self.home, "pause")
        first = self.start()
        paused = self.until(lambda s: s.get("state") == "paused")
        self.assertEqual(paused["step"], 0)
        self.assertEqual(paused["limits"]["cpu_fraction"], 0.5)
        self.assertLessEqual(
            paused["limits"]["ram_bytes"], hardware()["ram_bytes"] // 2
        )
        step, path = latest(self.home)
        self.assertEqual(step, 0)
        self.assertTrue(path.is_file())
        limits = Path(f"/proc/{paused['child_pid']}/limits").read_text()
        # CPU runtime: RLIMIT_AS. A CUDA runtime cannot use an address-space
        # cap; there the hard limit is the cgroup scope's memory.max.
        cgroup = Path(f"/proc/{paused['child_pid']}/cgroup").read_text().strip()
        memory_max = Path("/sys/fs/cgroup" + cgroup.split("::", 1)[-1]) / "memory.max"
        hard = memory_max.read_text().strip() if memory_max.is_file() else ""
        ram = paused["limits"]["ram_bytes"]
        self.assertTrue(
            str(ram) in limits  # the kernel rounds memory.max down to whole pages
            or (hard.isdigit() and 0 <= ram - int(hard) < os.sysconf("SC_PAGE_SIZE")),
            f"no RAM limit {paused['limits']['ram_bytes']}: memory.max={hard!r}\n{limits}",
        )
        command(self.home, "stop")
        self.assertEqual(first.wait(timeout=20), 0)
        self.assertEqual(
            json.loads((self.home / "state.json").read_text())["state"], "stopped"
        )
        command(self.home, "run")
        second = self.start()
        done = self.until(lambda s: s.get("state") == "completed")
        self.assertEqual(second.wait(timeout=10), 0)
        self.assertEqual(done["step"], 4)
        from ugin.modeltrain import load_checkpoint

        model, state = load_checkpoint(latest(self.home)[1], "cpu")
        self.assertEqual(state["step"], 4)
        self.assertTrue(model.history_complete)
        self.assertIsNotNone(state["optimizer"])
        self.assertEqual(len(list((self.home / "attempts").iterdir())), 2)

    def test_duplicate_supervisor_and_changed_plan_are_rejected(self):
        command(self.home, "pause")
        self.start()
        self.until(lambda s: s.get("state") == "paused")
        duplicate = self.start()
        self.assertNotEqual(duplicate.wait(timeout=10), 0)
        original = (self.home / "plan.json").read_bytes()
        try:
            (self.home / "plan.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "plan changed"):
                plan_at(self.home)
        finally:
            (self.home / "plan.json").write_bytes(original)

    def test_crashed_trainer_is_restarted_from_its_checkpoint(self):
        import signal

        command(self.home, "pause")
        supervisor = self.start()
        first = self.until(lambda s: s.get("state") == "paused")
        os.kill(first["child_pid"], signal.SIGKILL)
        self.until(
            lambda s: (
                s.get("state") == "paused"
                and s.get("child_pid") != first["child_pid"]
                and len(list((self.home / "attempts").glob("*/step-000000000.pt"))) == 2
            )
        )
        self.assertIsNone(supervisor.poll())
        command(self.home, "run")
        self.until(lambda s: s.get("state") == "completed")
        self.assertEqual(supervisor.wait(timeout=10), 0)
        self.assertEqual(latest(self.home)[0], 4)


class QuotaTests(unittest.TestCase):
    def test_single_core_overuse_requires_real_idle_time(self):
        now = [0.0]
        quota = CPUQuota(1, clock=lambda: now[0])
        now[0] = 1
        delay = quota.sample(1.0)
        self.assertGreaterEqual(delay, 1)
        now[0] += delay
        self.assertEqual(quota.sample(1.0), 0)
        with self.assertRaises(ValueError):
            CPUQuota(4, fraction=0.75)

    @unittest.skipUnless(sys.platform == "linux", "Linux compute lease")
    def test_compute_lease_blocks_a_second_heavy_job_before_import(self):
        import fcntl
        import signal

        lease = os.open(
            f"/tmp/ugin-compute-{os.getuid()}.lock",
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
            0o600,
        )
        fcntl.flock(lease, fcntl.LOCK_EX)
        child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "ugin.resourcechild",
                "--operation",
                "export",
                "--checkpoint",
                "/nonexistent-ugin-checkpoint",
                "--output",
                "/nonexistent-ugin-output",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            # Without its sandbox folder the task is refused before the lease.
            env=dict(os.environ, UGIN_SANDBOX_RW=tempfile.gettempdir()),
        )
        try:
            time.sleep(0.3)
            self.assertIsNone(child.poll())
            status = Path(f"/proc/{child.pid}/status").read_text()
            rss = int(
                next(
                    line.split()[1]
                    for line in status.splitlines()
                    if line.startswith("VmRSS:")
                )
            )
            self.assertLess(rss, 100 * 1024)  # No Torch allocator while waiting.
        finally:
            child.send_signal(signal.SIGTERM)
            child.wait(timeout=10)
            os.close(lease)


if __name__ == "__main__":
    unittest.main()

"""Hard cgroup limits for bounded training children (also in the CUDA env)."""

import fcntl
import importlib.util
import json
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from ugin.resourcechild import cgroup_prefix

AVAILABLE = bool(cgroup_prefix(256 * 1024**2, [0]))
PROJECT = Path(__file__).resolve().parents[1]
TORCH = importlib.util.find_spec("torch") is not None


def _state(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return None


class PrefixTests(unittest.TestCase):
    def test_opt_out_and_missing_tool_fall_back(self):
        with patch.dict(os.environ, {"UGIN_NO_CGROUP": "1"}):
            self.assertEqual(cgroup_prefix(10**9, [0, 1]), [])
        with patch("ugin.resourcechild.shutil.which", return_value=None):
            self.assertEqual(cgroup_prefix(10**9, [0, 1]), [])

    @unittest.skipUnless(AVAILABLE, "systemd user scope unavailable")
    def test_prefix_carries_the_fixed_limits(self):
        prefix = cgroup_prefix(123456789, [0, 1])
        self.assertIn("MemoryMax=123456789", prefix)
        self.assertIn("MemorySwapMax=0", prefix)
        self.assertIn("CPUQuota=200%", prefix)
        self.assertEqual(prefix[-1], "--")


@unittest.skipUnless(AVAILABLE, "systemd user scope unavailable")
class ScopeTests(unittest.TestCase):
    def run_scoped(self, code, memory=128 * 1024**2, **kwargs):
        return subprocess.run(
            cgroup_prefix(memory, [0]) + [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=60, **kwargs,
        )

    def test_memory_above_the_limit_is_killed(self):
        done = self.run_scoped("b = bytearray(400 * 1024**2); b[::4096] = b'x' * len(b[::4096])")
        self.assertIn(done.returncode, (-9, 137))
        ok = self.run_scoped("b = bytearray(16 * 1024**2); print('ok')")
        self.assertEqual((ok.returncode, ok.stdout.strip()), (0, "ok"))

    def test_scope_limit_is_visible_in_the_cgroup(self):
        done = self.run_scoped(
            "import pathlib;"
            "g = open('/proc/self/cgroup').read().split('::')[1].strip();"
            "print(pathlib.Path('/sys/fs/cgroup' + g, 'memory.max').read_text().strip())"
        )
        self.assertEqual(done.stdout.strip(), str(128 * 1024**2))

    def test_compute_lease_descriptor_survives_the_scope(self):
        with tempfile.TemporaryDirectory() as folder:
            lock = Path(folder) / "lease"
            fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            os.set_inheritable(fd, True)
            try:
                done = self.run_scoped(
                    f"import os; print(os.path.realpath('/proc/self/fd/{fd}'))",
                    pass_fds=(fd,),
                )
            finally:
                os.close(fd)
        self.assertEqual(done.stdout.strip(), str(lock.resolve()))


@unittest.skipUnless(sys.platform == "linux", "Linux parent-death signal")
class LifetimeTests(unittest.TestCase):
    """resourcechild.bind_lifetime: a throttled (SIGSTOPped) trainer must not
    outlive its worker; SIGTERM stays the default for graceful checkpoints."""

    CHILD = (
        "import ctypes, os, time\n"
        "from ugin.resourcechild import bind_lifetime\n"
        "bind_lifetime()\n"
        "value = ctypes.c_int()\n"
        "ctypes.CDLL(None).prctl(2, ctypes.byref(value), 0, 0, 0)  # GET_PDEATHSIG\n"
        "print(os.getpid(), value.value, flush=True)\n"
        "time.sleep(60)\n"
    )

    def supervised(self, death):
        """A supervisor process whose child binds its lifetime like resourcechild."""
        code = (
            "import os, subprocess, sys, time\n"
            "env = dict(os.environ)\n"
            "env.pop('UGIN_DEATH_SIGNAL', None)\n"
            + (f"env['UGIN_DEATH_SIGNAL'] = {death!r}\n" if death else "")
            + f"subprocess.Popen([sys.executable, '-c', {self.CHILD!r}],"
            " start_new_session=True, env=env)\n"
            "time.sleep(60)\n"
        )
        parent = subprocess.Popen(
            [sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
            cwd=PROJECT, env=os.environ | {"PYTHONPATH": str(PROJECT)},
        )
        self.addCleanup(parent.stdout.close)
        self.addCleanup(lambda: parent.poll() is None and parent.kill())
        ready, _, _ = select.select([parent.stdout], [], [], 30)
        self.assertTrue(ready, "child did not start")
        pid, value = map(int, parent.stdout.readline().split())
        handle = os.pidfd_open(pid)
        self.addCleanup(os.close, handle)

        def reap():
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        self.addCleanup(reap)
        return parent, pid, value, handle

    def freeze_and_orphan(self, parent, pid):
        os.killpg(pid, signal.SIGSTOP)  # the CPU throttle froze the trainer
        deadline = time.monotonic() + 5
        while _state(pid) != "T" and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(_state(pid), "T")
        parent.kill()  # worker crashed / USB stick pulled
        parent.wait()

    def test_frozen_child_dies_with_its_killed_supervisor(self):
        parent, pid, value, handle = self.supervised("KILL")
        self.assertEqual(value, signal.SIGKILL)
        self.freeze_and_orphan(parent, pid)
        ready, _, _ = select.select([handle], [], [], 5)
        self.assertTrue(ready, "frozen trainer survived its worker")

    def test_default_stays_sigterm_which_a_frozen_child_ignores(self):
        parent, pid, value, handle = self.supervised(None)
        self.assertEqual(value, signal.SIGTERM)  # graceful checkpoint path
        self.freeze_and_orphan(parent, pid)
        # Why the worker asks for KILL: SIGTERM stays pending while stopped.
        ready, _, _ = select.select([handle], [], [], 1)
        self.assertFalse(ready)
        self.assertEqual(_state(pid), "T")


@unittest.skipUnless(__import__("shutil").which("bwrap"), "bubblewrap unavailable")
class SandboxTests(unittest.TestCase):
    def run_sandboxed(self, code, writable, readable=None):
        from ugin.resourcechild import sandbox_prefix

        return subprocess.run(
            sandbox_prefix(str(writable), readable and str(readable))
            + [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=60,
        )

    def test_only_the_run_folder_is_writable_and_network_is_gone(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "run"
            run.mkdir()
            outside = Path(folder) / "outside.txt"
            code = (
                "import socket, tempfile, pathlib, sys\n"
                f"pathlib.Path({str(run)!r}, 'ok.txt').write_text('ok')\n"
                "tempfile.NamedTemporaryFile().close()\n"
                f"for target in ({str(outside)!r}, {str(PROJECT / 'sandbox.txt')!r}):\n"
                "    try:\n"
                "        pathlib.Path(target).write_text('x'); print('outside-writable')\n"
                "    except OSError: print('outside-readonly')\n"
                "try:\n"
                "    socket.create_connection(('1.1.1.1', 53), timeout=2); print('net')\n"
                "except OSError: print('no-net')\n"
                "print(sorted(i[1] for i in socket.if_nameindex()))\n"
            )
            # The run folder inside a read-only input folder, as in self-improvement.
            done = self.run_sandboxed(code, run, folder)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertTrue((run / "ok.txt").exists())
            self.assertFalse(outside.exists())
            self.assertFalse((PROJECT / "sandbox.txt").exists())
            self.assertEqual(done.stdout.count("outside-readonly"), 2)
            self.assertNotIn("outside-writable", done.stdout)
            self.assertIn("no-net", done.stdout)
            self.assertIn("['lo']", done.stdout)

    def test_host_sockets_shared_memory_and_processes_stay_out_of_reach(self):
        bus = Path(f"/run/user/{os.getuid()}/bus")
        with tempfile.TemporaryDirectory() as folder:
            inputs = Path(folder) / "inputs"
            run = inputs / "run"
            run.mkdir(parents=True)
            (inputs / "data.txt").write_text("input")
            hidden = Path(folder) / "agent.sock"  # like an ssh-agent under /tmp
            listener = socket.socket(socket.AF_UNIX)
            listener.bind(str(hidden))
            listener.listen()
            self.addCleanup(listener.close)
            # Personal files, user sockets and the rest of the project (README,
            # UGINDATA with the brain socket) are hidden; the package is not.
            package = Path(__file__).resolve().parents[1] / "ugin"
            home_probes = [str(p) for p in (
                package.parent / "README.md", package.parent / "UGINDATA",
                Path.home() / ".bashrc", Path.home() / ".cache") if p.exists()]
            marker = Path(f"/dev/shm/ugin-sandbox-probe-{os.getpid()}")
            marker.write_text("host")
            self.addCleanup(marker.unlink, missing_ok=True)
            code = (
                "import json, os, pathlib, socket\n"
                "def reach(path):\n"
                "    s = socket.socket(socket.AF_UNIX)\n"
                "    try:\n"
                "        s.connect(path); return True\n"
                "    except OSError: return False\n"
                "    finally: s.close()\n"
                "def writable(path):\n"
                "    try:\n"
                "        pathlib.Path(path).write_text('x'); return True\n"
                "    except OSError: return False\n"
                "try:\n"
                "    socket.create_connection(('1.1.1.1', 53), timeout=2); net = True\n"
                "except OSError: net = False\n"
                "print(json.dumps({\n"
                f"    'shm_marker': os.path.exists({str(marker)!r}),\n"
                "    'shm_write': writable('/dev/shm/ugin-sandbox-leak'),\n"
                f"    'bus': reach({str(bus)!r}),\n"
                f"    'agent': reach({str(hidden)!r}),\n"
                "    'x11': os.path.exists('/tmp/.X11-unix'),\n"
                "    'run_user': os.path.exists('/run/user'),\n"
                "    'net': net,\n"
                f"    'ro_read': pathlib.Path({str(inputs / 'data.txt')!r}).read_text(),\n"
                f"    'ro_write': writable({str(inputs / 'new.txt')!r}),\n"
                f"    'rw_write': writable({str(run / 'new.txt')!r}),\n"
                "    'env': [os.environ.get(k) for k in\n"
                "            ('DBUS_SESSION_BUS_ADDRESS', 'XDG_RUNTIME_DIR')],\n"
                "    'pids': sorted(int(p) for p in os.listdir('/proc') if p.isdigit()),\n"
                "    'dev': sorted(os.listdir('/dev')),\n"
                f"    'home_files': [os.path.exists(p) for p in {home_probes!r}],\n"
                f"    'package': os.path.exists({str(package / '__init__.py')!r}),\n"
                "}))\n"
            )
            done = self.run_sandboxed(code, run, inputs)
            self.assertEqual(done.returncode, 0, done.stderr)
            seen = json.loads(done.stdout)
            self.assertFalse(Path("/dev/shm/ugin-sandbox-leak").exists())
            self.assertFalse((inputs / "new.txt").exists())
            self.assertTrue((run / "new.txt").exists())
        self.assertTrue(home_probes)
        self.assertEqual(seen["home_files"], [False] * len(home_probes))
        self.assertTrue(seen["package"])
        self.assertFalse(seen["shm_marker"])
        self.assertFalse(seen["bus"])
        self.assertFalse(seen["agent"])
        self.assertFalse(seen["x11"])
        self.assertFalse(seen["run_user"])
        self.assertFalse(seen["net"])
        self.assertEqual(seen["ro_read"], "input")
        self.assertFalse(seen["ro_write"])
        self.assertTrue(seen["rw_write"])
        self.assertEqual(seen["env"], [None, None])
        # Own PID namespace: bubblewrap's init plus the probe, no host process.
        self.assertLessEqual(len(seen["pids"]), 3, seen["pids"])
        self.assertNotIn(os.getpid(), seen["pids"])
        # Only the GPU nodes of the host /dev are passed through.
        for name in seen["dev"]:
            self.assertTrue(
                name.startswith("nvidia") or name in {
                    "core", "fd", "full", "null", "ptmx", "pts", "random", "shm",
                    "stderr", "stdin", "stdout", "tty", "urandom", "zero",
                },
                name,
            )

    def test_host_signals_still_pause_resume_and_stop_the_pid_namespace(self):
        """bounded_task/modelcycle signal host PIDs; --unshare-pid must not
        hide the payload from SIGSTOP/SIGCONT or the group stop."""
        from ugin.resourcechild import sandbox_prefix
        from ugin.resourceguard import process_tree_usage

        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            beat = run / "beat"
            code = (
                "import pathlib, time\n"
                f"p = pathlib.Path({str(beat)!r})\n"
                "while True:\n"
                "    p.write_text(str(time.time())); time.sleep(0.05)\n"
            )
            child = subprocess.Popen(
                sandbox_prefix(str(run)) + [sys.executable, "-c", code],
                start_new_session=True,
            )
            pids = []
            try:
                deadline = time.monotonic() + 20
                while not beat.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(beat.exists())
                pids = process_tree_usage(child.pid)["pids"]
                self.assertGreaterEqual(len(pids), 3)  # bwrap, namespace init, payload
                os.killpg(child.pid, signal.SIGSTOP)
                for pid in pids:
                    os.kill(pid, signal.SIGSTOP)
                time.sleep(0.3)
                self.assertEqual({_state(pid) for pid in pids}, {"T"})
                frozen = beat.stat().st_mtime_ns
                time.sleep(0.5)
                self.assertEqual(beat.stat().st_mtime_ns, frozen)
                for pid in pids:
                    os.kill(pid, signal.SIGCONT)
                os.killpg(child.pid, signal.SIGCONT)
                time.sleep(0.5)
                self.assertNotEqual(beat.stat().st_mtime_ns, frozen)
                os.killpg(child.pid, signal.SIGTERM)  # modelcycle's graceful stop
                child.wait(timeout=10)
                deadline = time.monotonic() + 10
                while any(_state(pid) not in (None, "Z") for pid in pids):
                    self.assertLess(time.monotonic(), deadline, "payload survived")
                    time.sleep(0.05)
            finally:
                for pid in pids:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                if child.poll() is None:
                    child.kill()
                    child.wait()

    @unittest.skipUnless(TORCH, "torch unavailable")
    def test_real_sandboxed_train_and_evaluate_read_inputs_under_tmp(self):
        """The full bounded path (resourcechild, cgroup scope if available,
        bwrap) with the data in a read-only folder under the private /tmp."""
        import torch

        from ugin.learningplan import bounded_task
        from ugin.modeldata import prepare
        from ugin.studydata import rows

        device = "cuda" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder) / "home"
            cycle = home / "cycle"
            cycle.mkdir(parents=True)
            config = home / "config.json"
            config.write_text(json.dumps({
                "width": 16, "layers": 1, "heads": 2, "context": 192,
                "expansion": 3, "checkpoint_blocks": False,
            }))
            source = home / "source.jsonl"
            source.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                      for r in rows(0)))
            data = home / "data.sqlite"
            prepare(source, data, 192)
            before = sorted(p.name for p in home.iterdir())
            bounded_task(
                "train",
                ["--data", data, "--config", config, "--output", cycle / "run",
                 "--device", device, "--steps", 2, "--batch", 2, "--accumulate", 1,
                 "--warmup", 1, "--eval-every", 2, "--eval-limit", 8],
                cycle / "train.log", seconds=300,
                sandbox_rw=[cycle], sandbox_ro=[home],
            )
            checkpoint = cycle / "run" / "step-000000002.pt"
            self.assertTrue(checkpoint.is_file(), (cycle / "train.log").read_text())
            bounded_task(
                "evaluate",
                ["--checkpoint", checkpoint, "--data", data, "--limit", 8,
                 "--output", cycle / "eval.json", "--device", device],
                cycle / "eval.log", seconds=300,
                sandbox_rw=[cycle], sandbox_ro=[home],
            )
            report = json.loads((cycle / "eval.json").read_text())
            self.assertIn("nll", report)
            self.assertEqual(sorted(p.name for p in home.iterdir()), before)

    def test_refuses_dangerous_writable_paths(self):
        from ugin.resourcechild import sandbox_prefix

        # A parent of home would expose the hidden home again.
        for bad in ("/", "/tmp", str(Path.home()), str(Path.home().parent), "relative/dir"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sandbox_prefix(bad)
            with self.subTest(read_only=bad), self.assertRaises(ValueError):
                sandbox_prefix("/var", bad)
        with patch("ugin.resourcechild.shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                sandbox_prefix("/var")

"""Independent check that resource accounting includes nested solvers."""

import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from ugin.resourceguard import process_tree_usage, process_usage


@unittest.skipUnless(sys.platform == "linux", "Linux /proc accounting")
class ResourceTreeTests(unittest.TestCase):
    def test_nested_new_session_is_counted_and_reaped_cpu_is_retained(self):
        worker_script = """
import time
memory = bytearray(8 * 1024 * 1024)
deadline = time.process_time() + 0.2
while time.process_time() < deadline:
    pass
print('ready', flush=True)
time.sleep(30)
"""
        supervisor_script = """
import subprocess, sys
child = subprocess.Popen([sys.executable, '-c', sys.argv[1]], stdout=subprocess.PIPE,
                         text=True, start_new_session=True)
print(child.pid, flush=True)
assert child.stdout.readline().strip() == 'ready'
print('ready', flush=True)
sys.stdin.readline()
child.terminate()
child.wait(timeout=10)
print('reaped', flush=True)
sys.stdin.readline()
"""
        process = subprocess.Popen(
            [sys.executable, "-c", supervisor_script, worker_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        child_pid = None
        try:
            child_pid = int(process.stdout.readline())
            self.assertEqual(process.stdout.readline().strip(), "ready")
            self.assertNotEqual(os.getpgid(process.pid), os.getpgid(child_pid))
            only_parent = process_usage(process.pid)
            tree = process_tree_usage(process.pid)
            self.assertEqual(tree["process_count"], 2)
            self.assertGreaterEqual(
                tree["rss_bytes"] - only_parent["rss_bytes"], 8 * 1024**2
            )
            self.assertGreaterEqual(
                tree["cpu_seconds"] - only_parent["cpu_seconds"], 0.18
            )
            process.stdin.write("reap\n")
            process.stdin.flush()
            self.assertEqual(process.stdout.readline().strip(), "reaped")
            reaped = process_tree_usage(process.pid)
            self.assertEqual(reaped["process_count"], 1)
            self.assertGreaterEqual(reaped["cpu_seconds"], tree["cpu_seconds"] - 0.02)
            process.stdin.write("exit\n")
            process.stdin.flush()
            self.assertEqual(process.wait(timeout=10), 0)
        finally:
            if child_pid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(child_pid, signal.SIGKILL)
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)
            for stream in (process.stdin, process.stdout, process.stderr):
                stream.close()

    def test_replaced_root_is_rejected_and_invalid_pid_is_rejected(self):
        # (parent, started, ticks, rss_pages); an empty proc folder to scan
        with (
            tempfile.TemporaryDirectory() as proc,
            mock.patch(
                "ugin.resourceguard._tree_stat",
                side_effect=[(0, 1, 3, 4), (0, 2, 3, 4)],
            ),
            self.assertRaises(ProcessLookupError),
        ):
            process_tree_usage(100, proc=proc)
        for value in (0, -1, True, "123"):
            with self.subTest(value=json.dumps(value)), self.assertRaises(ValueError):
                process_tree_usage(value)


if __name__ == "__main__":
    unittest.main()

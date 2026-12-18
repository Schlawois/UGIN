import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ugin.flowlock import acquire


@unittest.skipUnless(sys.platform == "linux", "Linux coordinator lease")
class FlowLockTests(unittest.TestCase):
    def test_kernel_releases_lease_after_actual_process_kill(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            lease, ready = folder / "advance.lease", folder / "ready"
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import pathlib,sys,time;from ugin.flowlock import acquire;"
                    "lease=acquire(sys.argv[1]);pathlib.Path(sys.argv[2]).touch();time.sleep(30)",
                    str(lease),
                    str(ready),
                ]
            )
            try:
                import time

                deadline = time.monotonic() + 5
                while not ready.exists() and time.monotonic() < deadline:
                    self.assertIsNone(child.poll())
                    time.sleep(0.01)
                self.assertTrue(ready.exists())
                with self.assertRaisesRegex(RuntimeError, "already advancing"):
                    acquire(lease)
                child.kill()
                child.wait(timeout=5)
                with acquire(lease):
                    self.assertTrue(lease.exists())
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=5)

    def test_linked_or_other_writable_leases_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            original, linked = folder / "original", folder / "linked"
            original.touch(mode=0o600)
            os.link(original, linked)
            with self.assertRaisesRegex(RuntimeError, "Untrusted"):
                acquire(linked)
            linked.unlink()
            original.chmod(0o666)
            with self.assertRaisesRegex(RuntimeError, "Untrusted"):
                acquire(original)
            linked.symlink_to(original)
            with self.assertRaises(OSError):
                acquire(linked)


if __name__ == "__main__":
    unittest.main()

"""Local emergency stop: every UGIN process ends, nothing restarts."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "emergency-stop.sh"


@unittest.skipUnless(os.name == "posix" and os.getuid() != 0, "local mode, not as root")
class LocalEmergencyStopTests(unittest.TestCase):
    def test_frozen_and_running_processes_end_and_requests_say_stop(self):
        marker = f"ugin-stop-test-{uuid.uuid4().hex}"
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)
            for home in ("learning", "selfimprove"):
                (data / home).mkdir()
                (data / home / "request.json").write_text('{"desired":"run"}')
            victim = data / "owner-file.txt"
            victim.write_text("owner data")
            (data / "linked").mkdir()
            (data / "linked" / "request.json").symlink_to(victim)  # never followed
            code = "import time; time.sleep(120)"
            running = subprocess.Popen([sys.executable, "-c", code, marker])
            frozen = subprocess.Popen([sys.executable, "-c", code, marker])
            try:
                time.sleep(0.3)
                os.kill(frozen.pid, signal.SIGSTOP)  # like the CPU throttle
                done = subprocess.run(
                    ["bash", str(SCRIPT)], capture_output=True, text=True, timeout=60,
                    env=os.environ | {"UGIN_HOME": temp, "UGIN_PROCESS_PATTERN": marker})
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIsNotNone(running.wait(timeout=15))
                self.assertIsNotNone(frozen.wait(timeout=15))
            finally:
                for process in (running, frozen):
                    if process.poll() is None:
                        process.kill()
                        process.wait()
            for home in ("learning", "selfimprove"):
                self.assertEqual(json.loads((data / home / "request.json").read_text()),
                                 {"desired": "stop"})
            self.assertEqual(victim.read_text(), "owner data")


if __name__ == "__main__":
    unittest.main()

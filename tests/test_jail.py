"""Decision 16: jailed UGIN processes write only UGIN data, offline roles have
no network, and approvals never pass the USD gate."""

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from ugin import jail
from ugin.common import Denied, rpc, serve

PROJECT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("bwrap"), "bubblewrap unavailable")
class JailTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "UGINDATA"
        self.env = mock.patch.dict(os.environ, {"UGIN_HOME": str(self.data)})
        self.env.start()
        os.environ.pop("UGIN_JAIL", None)

    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()

    def run_jailed(self, role, code, **kw):
        return subprocess.run(jail.prefix(role, **kw) + [sys.executable, "-c", code],
                              capture_output=True, text=True, timeout=60, cwd=PROJECT)

    def test_offline_role_writes_only_ugin_data_and_has_no_network(self):
        secret = self.data / "state" / "usd"
        secret.mkdir(parents=True)
        (secret / "approval.key").write_text("key")
        outside = PROJECT / "jail-test.txt"  # /tmp is private in the jail
        code = (
            "import os, pathlib, socket\n"
            f"pathlib.Path({str(self.data / 'ok.txt')!r}).write_text('ok')\n"
            f"for target in ({str(outside)!r}, {str(Path.home() / '.ugin-jail-test')!r}):\n"
            "    try:\n"
            "        pathlib.Path(target).write_text('x'); print('outside-writable')\n"
            "    except OSError: print('outside-readonly')\n"
            f"print('secrets', os.listdir({str(secret)!r}))\n"
            f"print('runtime', os.listdir('/run/user/{os.getuid()}') if os.path.isdir('/run/user/{os.getuid()}') else [])\n"
            "print('net', sorted(i[1] for i in socket.if_nameindex()))\n"
            "print('jail', os.environ['UGIN_JAIL'], 'DBUS_SESSION_BUS_ADDRESS' in os.environ)\n"
        )
        done = self.run_jailed("offline", code, hidden=jail.guarded(self.data / "state"))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.data / "ok.txt").read_text(), "ok")
        self.assertEqual(done.stdout.count("outside-readonly"), 2)
        self.assertFalse(outside.exists())
        self.assertFalse((Path.home() / ".ugin-jail-test").exists())
        self.assertIn("secrets []", done.stdout)
        self.assertIn("runtime []", done.stdout)
        self.assertIn("net ['lo']", done.stdout)
        self.assertIn("jail offline False", done.stdout)
        self.assertEqual((secret / "approval.key").read_text(), "key")

    def test_compute_lease_is_shared_and_nesting_is_skipped(self):
        lease = jail.lease_file()
        code = f"import os; print(os.stat({str(lease)!r}).st_ino)"
        done = self.run_jailed("offline", code)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(int(done.stdout), os.stat(lease).st_ino)
        with mock.patch.dict(os.environ, {"UGIN_JAIL": "offline"}):
            self.assertEqual(jail.prefix("offline"), [])
            self.assertEqual(jail.prefix("online"), [])  # offline is stricter
        with mock.patch.dict(os.environ, {"UGIN_JAIL": "online"}):
            self.assertNotEqual(jail.prefix("offline"), [])

    def test_online_role_still_cannot_write_outside(self):
        outside = PROJECT / "jail-test.txt"
        code = (f"import pathlib\ntry:\n    pathlib.Path({str(outside)!r}).write_text('x')\n"
                "except OSError: print('readonly')\n")
        done = self.run_jailed("online", code)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("readonly", done.stdout)
        self.assertFalse(outside.exists())

    def test_without_bubblewrap_nothing_starts(self):
        with mock.patch("shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                jail.prefix("offline")


class UsdGateTests(unittest.TestCase):
    def test_gate_forwards_requests_but_never_approvals(self):
        from ugin.__main__ import usd_gate

        with tempfile.TemporaryDirectory() as temp:
            admin, public = Path(temp) / "admin.sock", Path(temp) / "usd.sock"
            stop = threading.Event()
            seen = []

            def usd(_uid, msg):
                seen.append(msg["op"])
                return {"op": msg["op"], "params": msg["params"]}

            threading.Thread(target=serve, args=(admin, usd, stop), daemon=True).start()
            threading.Thread(target=usd_gate, args=(public, admin, stop), daemon=True).start()
            try:
                deadline = time.monotonic() + 10
                while True:  # both listen, not only exist
                    try:
                        rpc(admin, "health"), rpc(public, "health")
                        break
                    except OSError:
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(0.05)
                seen.clear()
                self.assertEqual(rpc(public, "request", {"action": "download"}),
                                 {"op": "request", "params": {"action": "download"}})
                for op in ("admin.open", "admin.challenge", "admin.confirm", "research.intent"):
                    with self.assertRaises(Denied):
                        rpc(public, op)
                self.assertEqual(seen, ["request"])  # approvals never reached the USD
                self.assertEqual(rpc(admin, "admin.open"), {"op": "admin.open", "params": {}})
            finally:
                stop.set()


if __name__ == "__main__":
    unittest.main()

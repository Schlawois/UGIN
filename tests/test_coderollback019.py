import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path

from ugin.coderollback import rollback
from ugin.common import Denied, read_json
from ugin.maintenance import apply_receipt, receipt_for
from ugin.security import build_manifest

PROJECT = Path(__file__).resolve().parent.parent


class CodeRollbackTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config, self.installation, self.admin = (
            self.root / p for p in ("config", "installation", "admin")
        )
        self.config.mkdir()
        self.target = self.installation / "ugin/domains.py"
        self.target.parent.mkdir(parents=True)
        self.target.write_text("VALUE = 1\n")
        for name in ("core.json", "policy.json"):
            (self.config / name).write_bytes((PROJECT / "config" / name).read_bytes())
        build_manifest(
            self.config,
            [self.target, self.config / "core.json", self.config / "policy.json"],
        )
        self.key = self.root / "key"
        self.key.write_bytes(b"x" * 32)
        self.request = "a" * 32
        source = "VALUE = 2\n"
        params = {
            "module": "domains",
            "source": source,
            "experiment": "b" * 32,
            "sha256": hashlib.sha256(source.encode()).hexdigest(),
            "old_sha256": hashlib.sha256(self.target.read_bytes()).hexdigest(),
        }
        expires = time.time() + 60
        receipt = {
            "status": "admin_worker_required",
            "action": "code.update",
            "params": params,
            "request": self.request,
            "expires": expires,
            "receipt": receipt_for(
                self.key.read_bytes(), "code.update", params, self.request, expires
            ),
        }
        apply_receipt(
            receipt,
            config=self.config,
            installation=self.installation,
            admin_state=self.admin,
            key_path=self.key,
            require_root=False,
            service_stopper=lambda: None,
        )

    def tearDown(self):
        self.temp.cleanup()

    def restore(self):
        return rollback(
            self.request,
            config=self.config,
            installation=self.installation,
            admin_state=self.admin,
            require_root=False,
            service_stopper=lambda: None,
        )

    def test_real_authorized_update_rolls_back_bytes_and_rebuilds_manifest(self):
        self.assertEqual(self.target.read_text(), "VALUE = 2\n")
        result = self.restore()
        self.assertEqual(result["status"], "rolled_back")
        self.assertEqual(self.target.read_text(), "VALUE = 1\n")
        manifest = read_json(self.config / "integrity.json")
        self.assertTrue(
            all(
                hashlib.sha256(Path(path).read_bytes()).hexdigest() == value
                for path, value in manifest["files"].items()
            )
        )
        with self.assertRaises(Denied):
            self.restore()
        self.assertEqual(result["services"], "stopped")

    def test_later_or_corrupted_code_is_not_silently_overwritten(self):
        self.target.write_text("UNEXPECTED = 3\n")
        with self.assertRaisesRegex(Denied, "changed after"):
            self.restore()
        self.assertEqual(self.target.read_text(), "UNEXPECTED = 3\n")

    def test_protected_path_cannot_be_selected_by_a_modified_backup(self):
        path = self.admin / (self.request + ".backup.json")
        value = read_json(path)
        value["path"] = str(self.installation / "ugin/security.py")
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(Denied, "Protected"):
            self.restore()

    def test_other_integrity_damage_blocks_restore(self):
        with (self.config / "core.json").open("ab") as stream:
            stream.write(b" ")
        with self.assertRaisesRegex(Denied, "Another protected"):
            self.restore()
        self.assertEqual(self.target.read_text(), "VALUE = 2\n")


if __name__ == "__main__":
    unittest.main()

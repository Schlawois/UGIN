"""P1.3: a result arriving after an owner pause is quarantined, never booked."""

import json
import tempfile
import threading
import unittest
from pathlib import Path

from ugin.modeldata import prepare
from ugin.modelnet import Client, Queue, make_server

CONFIG = {"width": 16, "layers": 1, "heads": 2, "context": 96, "expansion": 2,
          "checkpoint_blocks": False}


class ResultQuarantineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        rows = [dict(domain="Mathematik", question=f"{n}+2?", answer=str(n + 2),
                     family=f"q-{n}", provenance="synthetic test", license="local test")
                for n in range(30)]
        (root / "d.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        prepare(root / "d.jsonl", root / "d.sqlite", 96)
        self.queue = Queue(root / "main")
        self.queue.add_worker("one", root / "cred.json")
        self.credentials = json.loads((root / "cred.json").read_text())
        self.job = self.queue.submit(root / "d.sqlite", CONFIG, steps=5)
        self.server = make_server(self.queue, "127.0.0.1", 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.client = Client(f"http://127.0.0.1:{self.server.server_port}", self.credentials)
        self.result = root / "fake-result.pt"
        self.result.write_bytes(b"worker result bytes" * 100)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.temp.cleanup()

    def booked(self):
        with self.queue.connect() as db:
            return db.execute("SELECT state,result FROM jobs WHERE id=?", (self.job,)).fetchone()

    def test_upload_after_pause_is_quarantined_with_binding(self):
        lease = self.client.request("/claim")["lease"]
        self.queue.control(self.job, "pause")
        with self.assertRaises(PermissionError):
            self.client.request(f"/jobs/{self.job}/result", lease=lease, upload=self.result)
        state, result = self.booked()
        self.assertEqual((state, result), ("leased", None))
        results = self.queue.root / "results"
        self.assertEqual([p.name for p in results.glob(f"{self.job}-*.pt")], [])
        (kept,) = (results / "unbooked").glob(f"{self.job}-*.pt")
        self.assertEqual(kept.read_bytes(), self.result.read_bytes())
        record = json.loads(kept.with_suffix(".json").read_text())
        self.assertEqual((record["job"], record["worker"]), (self.job, "one"))
        self.assertEqual(kept.stat().st_mode & 0o077, 0)

    def test_normal_upload_is_booked(self):
        lease = self.client.request("/claim")["lease"]
        reply = self.client.request(f"/jobs/{self.job}/result", lease=lease, upload=self.result)
        self.assertEqual(reply["status"], "quarantined_not_promoted")
        self.assertEqual(self.booked()[0], "completed")
        self.assertFalse((self.queue.root / "results" / "unbooked").exists())

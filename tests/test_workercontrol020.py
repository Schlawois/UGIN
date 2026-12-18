import importlib.util
import json
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from ugin.modelnet import Client, Queue, make_server, work_once


class WorkerQueueControlTests(unittest.TestCase):
    def test_pause_survives_restart_and_stopped_job_cannot_be_resurrected(self):
        with tempfile.TemporaryDirectory() as temporary:
            home = Path(temporary)
            queue = Queue(home)
            job = "a" * 32
            with queue.connect() as db:
                db.execute(
                    "INSERT INTO jobs VALUES (?,?,?,NULL,NULL,0,NULL)",
                    (job, json.dumps({"id": job}), "queued"),
                )
            self.assertEqual(queue.control(job, "pause")["state"], "queued")
            queue = Queue(home)
            self.assertIsNone(queue.claim("one"))
            queue.control(job, "run")
            assignment = queue.claim("one")
            queue.control(job, "pause")
            self.assertEqual(
                queue.renew(job, "one", assignment["lease"])["desired"], "pause"
            )
            with self.assertRaises(PermissionError):
                queue.renew(job, "two", assignment["lease"])
            with self.assertRaises(PermissionError):
                queue.complete(job, "one", assignment["lease"], "forbidden.pt")
            self.assertEqual(queue.control(job, "stop")["state"], "cancelled")
            self.assertEqual(
                queue.renew(job, "one", assignment["lease"]),
                {"renewed": False, "desired": "stop"},
            )
            with self.assertRaises(PermissionError):
                queue.assigned(job, "one", assignment["lease"])
            with self.assertRaises(PermissionError):
                queue.complete(job, "one", assignment["lease"], "forbidden.pt")
            for desired in ("run", "pause"):
                with self.subTest(desired=desired), self.assertRaises(ValueError):
                    queue.control(job, desired)
            self.assertIsNone(queue.claim("one"))
            for desired in (True, None, "execute", "RUN"):
                with self.subTest(desired=desired), self.assertRaises(ValueError):
                    queue.control(job, desired)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional training dependency")
class WorkerRemoteControlTests(unittest.TestCase):
    def setUp(self):
        from tests.test_modelcore import ModelTests

        ModelTests.setUp(self)

    def tearDown(self):
        self.temp.cleanup()

    def wait_until(self, predicate, seconds=20):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            value = predicate()
            if value:
                return value
            time.sleep(0.05)
        self.fail("Bounded worker condition did not arrive")

    def test_real_worker_pause_resume_and_stop_without_result_upload(self):
        queue = Queue(self.root / "main")
        credentials = self.root / "credentials.json"
        queue.add_worker("one", credentials)
        job = queue.submit(self.data, asdict(self.config), steps=10000)
        server = make_server(queue, "127.0.0.1", 0)
        serving = threading.Thread(target=server.serve_forever, daemon=True)
        serving.start()
        client = Client(
            f"http://127.0.0.1:{server.server_port}",
            json.loads(credentials.read_text()),
        )
        worker_home = self.root / "worker"

        def trainer():
            paths = list(worker_home.glob("workers/*/control/trainer.json"))
            return json.loads(paths[0].read_text()) if paths else None

        def state():
            paths = list(worker_home.glob("workers/*/resources.json"))
            return json.loads(paths[0].read_text()) if paths else None

        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(
            work_once, worker_home, client, max_steps=10000, max_seconds=50
        )
        try:
            self.wait_until(lambda: trainer() and trainer()["step"] >= 1)
            queue.control(job, "pause")
            self.wait_until(lambda: state() and state().get("desired") == "pause")
            time.sleep(0.2)
            paused_step = trainer()["step"]
            time.sleep(0.5)
            self.assertEqual(trainer()["step"], paused_step)
            self.assertFalse(future.done())
            queue.control(job, "run")
            self.wait_until(lambda: trainer()["step"] > paused_step)
            queue.control(job, "stop")
            outcome = future.result(timeout=20)
            self.assertEqual(outcome, {"status": "cancelled", "result_uploaded": False})
            self.assertEqual(trainer()["state"], "stopped")
            self.assertEqual(state()["state"], "stopped")
            self.assertFalse(state()["forced_stop"])
            self.assertTrue(Path(trainer()["checkpoint"]).is_file())
            self.assertEqual(list((queue.root / "results").iterdir()), [])
            with queue.connect() as db:
                self.assertEqual(
                    db.execute(
                        "SELECT state,result FROM jobs WHERE id=?", (job,)
                    ).fetchone(),
                    ("cancelled", None),
                )
                lease = db.execute(
                    "SELECT lease FROM jobs WHERE id=?", (job,)
                ).fetchone()[0]
            with self.assertRaises(PermissionError):
                client.request(f"/jobs/{job}/renew", lease="other-lease")
            with self.assertRaises(PermissionError):
                client.request(f"/jobs/{job}/control", lease=lease)
            self.assertEqual(
                client.request(f"/jobs/{job}/renew", lease=lease)["desired"], "stop"
            )
        finally:
            queue.control(job, "stop")
            pool.shutdown(wait=True)
            server.shutdown()
            server.server_close()
            serving.join()


if __name__ == "__main__":
    unittest.main()

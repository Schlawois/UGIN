"""USB-stick workers: streaming progress, takeover after a pulled stick, builder.

The end-to-end test runs real stick folders (built by the stick builder, code
imported from the stick's own app folder) against a TLS gateway. Stick A is
stopped with Ctrl+C (hands the job back), restarted and then killed without
any clean-up (a pulled stick); stick B finishes the job from the last upload.
The final weights and optimizer state must equal an uninterrupted run.
"""

import contextlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import asdict
from pathlib import Path

from ugin import modelnet, stickbuilder, stickworker, workergateway
from ugin.modeldata import prepare
from ugin.modelnet import Queue
from ugin.modeltypes import ModelConfig

TORCH = importlib.util.find_spec("torch") is not None
OPENSSL = shutil.which("openssl") is not None
CONFIG = ModelConfig(width=16, layers=1, heads=2, context=96, checkpoint_blocks=False)


def dataset(root):
    rows = [dict(domain="Mathematik", question=f"{n}+1?", answer=str(n + 1),
                 family=f"test-{n}", provenance="synthetic test", license="local test")
            for n in range(30)]
    source = root / "data.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    prepare(source, root / "data.sqlite", 96)
    return root / "data.sqlite"


def si_read(path):
    return json.loads(Path(path).read_text())


def line(step, nll=1.0, norm=0.5):
    return json.dumps({"step": step, "train_nll": nll, "gradient_norm": norm})


def wait_for(condition, seconds, what):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = condition()
        if value:
            return value
        time.sleep(0.2)
    raise AssertionError(f"Timed out waiting for {what}")


class QueueStreamingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = dataset(self.root)
        self.queue = Queue(self.root / "main", lease_seconds=10)
        for name in ("a", "b"):
            self.queue.add_worker(name, self.root / f"{name}.json")
        self.job = self.queue.submit(self.data, asdict(CONFIG), 50)

    def tearDown(self):
        self.temp.cleanup()

    def blob(self, text):
        path = self.root / f"upload-{time.time_ns()}"
        path.write_text(text)
        return path

    def expire(self, job):
        with self.queue.connect() as db:
            db.execute("UPDATE jobs SET deadline=0 WHERE id=?", (job,))

    def test_hello_overview_and_bounds(self):
        self.queue.hello("a", {"system": "Linux", "cpus": 4})
        hosts = self.queue.overview(90)["hosts"]
        self.assertEqual([(h["worker"], h["online"], h["info"]["cpus"]) for h in hosts],
                         [("a", True, 4)])
        with self.assertRaises(ValueError):
            self.queue.hello("a", {"x": "y" * modelnet.MAX_HELLO})
        # A hostile stick cannot place markup or odd types in the portal.
        self.queue.hello("a", {"system": "<script>x</script>", "cpus": "8<b>", "gpu": None,
                               "ram_bytes": 2**33, "user": "benutzer", "machine": "x86_64"})
        info = self.queue.overview(90)["hosts"][0]["info"]
        self.assertEqual(info, {"gpu": None, "ram_bytes": 2**33, "machine": "x86_64"})
        panel = workergateway.StickPanel(self.root)
        self.assertEqual(panel._host({"system": "<i>", "cpus": "8", "ram_bytes": "1"}),
                         "&lt;i&gt; None, 0 Kerne, 0.0 GB, keine GPU")
        self.assertEqual(self.queue.overview(0)["hosts"][0]["online"], False)
        self.assertEqual(self.queue.overview()["jobs"][0]["progress_step"], None)

    def test_progress_keeps_newest_and_takeover_resumes_from_it(self):
        spec = self.queue.claim("a")
        self.assertNotIn("resume", spec)
        lease = spec["lease"]
        self.queue.record_progress(self.job, "a", lease, 10, "1" * 64, self.blob("ten"))
        self.queue.record_progress(self.job, "a", lease, 20, "2" * 64, self.blob("twenty"))
        # An older or repeated upload never replaces (or deletes) the newest.
        self.assertEqual(self.queue.record_progress(
            self.job, "a", lease, 15, "3" * 64, self.blob("old"))["kept_step"], 20)
        self.queue.record_progress(self.job, "a", lease, 20, "2" * 64, self.blob("twenty"))
        # The same step retried after the lease ended deletes nothing recorded.
        with self.queue.connect() as db:
            db.execute("UPDATE jobs SET deadline=? WHERE id=?", (time.time() + 60, self.job))
        real, spec_a = self.queue.assigned, self.queue.assigned(self.job, "a", lease)
        self.queue.assigned = lambda *a: spec_a
        with self.queue.connect() as db:
            db.execute("UPDATE jobs SET lease='other' WHERE id=?", (self.job,))
        with self.assertRaises(PermissionError):
            self.queue.record_progress(self.job, "a", lease, 20, "2" * 64, self.blob("twenty"))
        self.queue.assigned = real
        with self.queue.connect() as db:
            db.execute("UPDATE jobs SET lease=? WHERE id=?", (lease, self.job))
        self.assertTrue(self.queue.partial(self.job)["path"].exists())
        partial = self.queue.partial(self.job)
        self.assertEqual((partial["step"], partial["path"].read_text()), (20, "twenty"))
        self.assertEqual(len(list(partial["path"].parent.iterdir())), 1)
        for step in (0, 50, "7"):
            with self.assertRaises(ValueError):
                self.queue.record_progress(self.job, "a", lease, step, "4" * 64,
                                           self.blob("x"))
        with self.assertRaises(PermissionError):  # foreign lease
            self.queue.record_progress(self.job, "b", lease, 30, "4" * 64, self.blob("x"))
        self.assertIsNone(self.queue.claim("b"))  # lease still valid
        self.expire(self.job)  # stick pulled: no renewals any more
        spec = self.queue.claim("b")
        self.assertEqual(spec["resume"], {"step": 20, "sha256": "2" * 64})
        with self.assertRaises(PermissionError):  # the old holder lost all rights
            self.queue.record_progress(self.job, "a", lease, 30, "5" * 64, self.blob("x"))
        # Checked again inside the transaction: once stopped, an upload that
        # already passed the first check is not recorded and deletes nothing.
        lease = spec["lease"]
        self.queue.control(self.job, "stop")
        self.queue.assigned = lambda *a: spec  # the upload passed its first check before
        with self.assertRaises(PermissionError):
            self.queue.record_progress(self.job, "b", lease, 30, "6" * 64, self.blob("x"))
        self.assertEqual(self.queue.partial(self.job)["step"], 20)
        self.assertTrue(self.queue.partial(self.job)["path"].exists())

    def test_metrics_merge_overlapping_takeover_by_step(self):
        lease = self.queue.claim("a")["lease"]
        self.queue.record_metrics(self.job, "a", lease, "\n".join(line(s, 9.0) for s in (1, 2, 3)))
        self.expire(self.job)
        lease = self.queue.claim("b")["lease"]
        self.queue.record_metrics(self.job, "b", lease, "\n".join(line(s, 1.0) for s in (3, 4)))
        merged = self.queue.metrics(self.job)
        self.assertEqual([m["step"] for m in merged], [1, 2, 3, 4])
        self.assertEqual(merged[2]["train_nll"], 1.0)  # the resumed worker's value
        for bad in ('{"step": "x"}', line(0), line(51), '{"step": 5, "train_nll": 1}',
                    line(5, float("nan")), json.dumps({"step": 5, "train_nll": 1,
                                                       "gradient_norm": "x"}), "[1]"):
            with self.assertRaises(ValueError):
                self.queue.record_metrics(self.job, "b", lease, bad)

    def test_release_requeues_keeps_progress_and_is_counted_per_worker(self):
        def cool_down():  # pretend the back-off period has passed
            with self.queue.connect() as db:
                db.execute("UPDATE worker_releases SET last=0")

        for attempt in range(1, modelnet.MAX_RELEASES + 1):
            spec = self.queue.claim("a")
            if attempt == 1:
                self.queue.record_progress(self.job, "a", spec["lease"], 5, "6" * 64,
                                           self.blob("five"))
            else:
                self.assertEqual(spec["resume"]["step"], 5)
            result = self.queue.release(self.job, "a", spec["lease"])
            with self.assertRaises(PermissionError):  # a release ends the lease
                self.queue.assigned(self.job, "a", spec["lease"])
            self.assertIsNone(self.queue.claim("a"))  # no instant re-claim
            cool_down()
        self.assertEqual(result, {"status": "queued", "releases": modelnet.MAX_RELEASES})
        # This host gave it back too often; another worker still gets it.
        self.assertIsNone(self.queue.claim("a"))
        self.assertEqual(self.queue.claim("b")["resume"]["step"], 5)

    def test_finished_job_files_are_purged(self):
        spec = self.queue.claim("a")
        self.queue.record_progress(self.job, "a", spec["lease"], 5, "6" * 64, self.blob("five"))
        self.queue.record_metrics(self.job, "a", spec["lease"], line(1))
        with self.assertRaises(ValueError):  # still running
            self.queue.purge(self.job)
        partial = self.queue.partial(self.job)["path"]
        self.queue.control(self.job, "stop")
        self.queue.purge(self.job)
        self.assertFalse(partial.exists())
        self.assertEqual((self.queue.partial(self.job), self.queue.metrics(self.job)), (None, []))

    def test_revoked_stick_loses_access_and_its_job_is_requeued(self):
        base = self.root / "base"
        credential = workergateway.create_stick(base, "friend")
        with self.assertRaises(ValueError):
            workergateway.create_stick(base, "friend")
        q = workergateway.queue(base)
        self.assertTrue(q.authenticate("friend", credential["token"]))
        job = q.submit(self.data, asdict(CONFIG), 5)
        self.assertEqual(q.claim("friend")["id"], job)
        for bad in ("../network/queue", "", "x" * 65):
            with self.assertRaises(ValueError):
                workergateway.revoke_stick(base, bad)
        # Its upload and an uncollected finished result must not be used later.
        with q.connect() as db:
            lease = db.execute("SELECT lease FROM jobs WHERE id=?", (job,)).fetchone()[0]
        q.record_progress(job, "friend", lease, 2, "8" * 64, self.blob("poisoned"))
        done = q.submit(self.data, asdict(CONFIG), 5)
        q.add_worker("other", self.root / "other.json")
        with q.connect() as db:
            db.execute("UPDATE jobs SET state='completed',worker='friend',result='r.pt' WHERE id=?",
                       (done,))
        (q.root / "results" / "r.pt").write_text("poisoned result")
        # A third job: "other" continued from the friend's upload and is still
        # running; everything built on the revoked stick restarts from scratch.
        derived = q.submit(self.data, asdict(CONFIG), 5)
        with q.connect() as db:
            db.execute("UPDATE jobs SET state='leased',worker='friend',lease='l1',deadline=? "
                       "WHERE id=?", (time.time() + 60, derived))
        q.record_progress(derived, "friend", "l1", 2, "a" * 64, self.blob("friend"))
        with q.connect() as db:
            db.execute("UPDATE jobs SET worker='other',lease='l2' WHERE id=?", (derived,))
        q.record_progress(derived, "other", "l2", 3, "b" * 64, self.blob("derived"))
        summary = workergateway.revoke_stick(base, "friend")
        self.assertEqual((summary["discarded_results"], summary["discarded_uploads"]), (1, 2))
        self.assertIsNone(q.partial(derived))
        with self.assertRaises(PermissionError):  # its holder lost the lease
            q.record_progress(derived, "other", "l2", 4, "c" * 64, self.blob("more"))
        self.assertFalse(q.authenticate("friend", credential["token"]))
        self.assertFalse((q.root / "results" / "r.pt").exists())
        with q.connect() as db:
            self.assertEqual(db.execute("SELECT state FROM jobs WHERE id=?", (job,)).fetchone(),
                             ("queued",))
            self.assertEqual(db.execute("SELECT state FROM jobs WHERE id=?", (done,)).fetchone(),
                             ("failed",))
        for _ in range(2):
            self.assertNotIn("resume", q.claim("other"))


class TransferTests(unittest.TestCase):
    """Client, server and streamer behaviour around unreliable connections."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def fake_server(self, status, body, length):
        import http.server

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(status)
                self.send_header("Content-Length", str(length))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                self.connection.shutdown(2)  # close early, without an error

            do_POST = do_GET

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.handle_request, daemon=True).start()
        self.addCleanup(server.server_close)
        return modelnet.Client(f"http://127.0.0.1:{server.server_port}",
                               {"worker": "a", "token": "t"})

    def test_short_download_is_a_transfer_fault_not_a_bad_job(self):
        client = self.fake_server(200, b"x" * 400, 1000)
        target = self.root / "data.sqlite"
        with self.assertRaises(ConnectionError):
            client.request("/jobs/x/data", method="GET", download=target)
        self.assertFalse(target.exists())

    def test_busy_coordinator_is_retried_later(self):
        client = self.fake_server(429, b"{}", 2)
        with self.assertRaises(ConnectionError):
            client.request("/jobs/x/progress", body=b"{}")

    def test_streamer_uploads_newest_checkpoint_after_its_curve_and_cleans_up(self):
        run = self.root / "run"
        run.mkdir()
        for step in (3, 6):
            (run / f"step-{step:09d}.pt").write_text(str(step))
        (run / "metrics.jsonl").write_text("".join(line(n) + "\n" for n in range(1, 7)))
        calls = []

        class Client:
            def request(self, route, lease=None, upload=None, body=None, headers=None):
                calls.append(route.rsplit("/", 1)[1])
                if route.endswith("/metrics"):
                    # A checkpoint written while the curve is sent is not
                    # uploaded before its own lines.
                    (run / "step-000000007.pt").write_text("7")
                    if rejecting:
                        raise PermissionError("rejected lines")

        rejecting = False
        streamer = modelnet.Streamer(Client(), "/jobs/x", "lease", run, threading.Event())
        streamer.flush()
        self.assertEqual(calls, ["metrics", "progress"])
        self.assertEqual(streamer.sent_step, 6)
        self.assertEqual(sorted(p.name for p in run.glob("step-*.pt")),
                         ["step-000000006.pt", "step-000000007.pt"])
        # Rejected lines: no checkpoint past them, so a takeover has no gap.
        rejecting = True
        with (run / "metrics.jsonl").open("a") as stream:
            stream.write(line(7) + "\n")
        streamer.flush()
        self.assertEqual(calls, ["metrics", "progress", "metrics"])
        self.assertEqual(streamer.sent_step, 6)

    def test_checkpoint_waits_for_its_metric_line(self):
        run = self.root / "run"
        run.mkdir()
        (run / "step-000000100.pt").write_text("eval checkpoint")  # written before its line
        (run / "metrics.jsonl").write_text("".join(line(n) + "\n" for n in range(1, 100)))
        calls = []

        class Client:
            def request(self, route, lease=None, upload=None, body=None, headers=None):
                calls.append(route.rsplit("/", 1)[1])

        streamer = modelnet.Streamer(Client(), "/jobs/x", "lease", run, threading.Event())
        streamer.flush()
        self.assertEqual(calls, ["metrics"])
        with (run / "metrics.jsonl").open("a") as stream:
            stream.write(line(100) + "\n")
        streamer.flush()
        self.assertEqual(calls, ["metrics", "metrics", "progress"])

    def test_connection_caps_and_head_deadline(self):
        import http.server
        import socket as sockets

        from ugin import netguard

        class Server(netguard.GuardedServer, http.server.ThreadingHTTPServer):
            max_per_client = 2
            daemon_threads = True

            def handle_error(self, *args):
                pass  # the cut connections are the point of this test

        class Handler(netguard.GuardedHandler, http.server.BaseHTTPRequestHandler):
            head_seconds = 1

            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        server = Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        address = ("127.0.0.1", server.server_port)
        slow = [sockets.create_connection(address) for _ in range(2)]
        for connection in slow:
            connection.sendall(b"GET / HTTP/1.1\r\n")  # and then only a trickle
            self.addCleanup(connection.close)
        time.sleep(0.3)
        third = sockets.create_connection(address)
        third.settimeout(5)
        self.assertEqual(third.recv(1), b"")  # over the per-address cap: dropped
        third.close()
        time.sleep(0.6)
        for connection in slow:
            connection.settimeout(5)
            with contextlib.suppress(OSError):  # may already be cut
                connection.sendall(b"X-Trickle: 1\r\n")
        time.sleep(0.6)
        for connection in slow:  # head not done within 1 s: cut by the server
            try:
                self.assertEqual(connection.recv(1), b"")
            except ConnectionResetError:
                pass
        time.sleep(0.3)
        with sockets.create_connection(address, timeout=5) as fresh:  # slots free again
            fresh.sendall(b"GET / HTTP/1.0\r\n\r\n")
            self.assertIn(b"200", fresh.recv(100))

    @unittest.skipUnless(OPENSSL, "openssl required")
    def test_uploads_are_bounded_by_the_job(self):
        from ugin.webportal import make_certificate

        data = dataset(self.root)
        queue = Queue(self.root / "main", lease_seconds=10)
        queue.add_worker("a", self.root / "a.json")
        job = queue.submit(data, asdict(CONFIG), 5)
        web = self.root / "web"
        web.mkdir()
        cert, key = make_certificate(web)
        server = modelnet.make_server(queue, "127.0.0.1", 0, str(cert), str(key),
                                      upload_limit=lambda spec: 100)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        client = stickworker.pinned_client(f"https://127.0.0.1:{server.server_port}",
                                           json.loads((self.root / "a.json").read_text()), cert)
        spec = client.request("/claim")
        old = modelnet.make_server(queue, "127.0.0.1", 0, str(cert), str(key),
                                   trainer=lambda: "0" * 64)
        threading.Thread(target=old.serve_forever, daemon=True).start()
        self.addCleanup(old.server_close)
        self.addCleanup(old.shutdown)
        stale = stickworker.pinned_client(f"https://127.0.0.1:{old.server_port}",
                                          json.loads((self.root / "a.json").read_text()), cert)
        with self.assertRaisesRegex(PermissionError, "trainer differs"):
            stale.request("/claim")  # another trainer version gets no job
        big = self.root / "big.pt"
        big.write_bytes(b"0" * 101)
        with self.assertRaises(PermissionError):
            client.request(f"/jobs/{job}/progress", lease=spec["lease"], upload=big,
                           headers={"X-Step": "2"})
        self.assertEqual(list((queue.root / "results").glob("tmp*")), [])


SETTINGS = {"lr": 0.001, "seed": 1, "warmup": 0, "precision": "float32", "focus_domain": None}


class StickPoolTests(unittest.TestCase):
    """Self-improvement runs lent to sticks: take, wait, continue here, withdraw."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = dataset(self.root)
        self.base = self.root / "base"
        workergateway.create_stick(self.base, "s")
        self.queue = workergateway.queue(self.base)
        self.ticks = []
        self.pool = workergateway.StickPool(self.base, poll=0, sleep=self.tick)
        self.folder = self.root / "cycle" / "seed-1"

    def tearDown(self):
        self.temp.cleanup()

    def tick(self, _):
        self.ticks.append(1)
        if len(self.ticks) > 200:
            raise AssertionError("pool waits forever")
        if hasattr(self, "during_wait"):
            self.during_wait()

    def offer(self):
        return self.pool.offer(self.folder, self.data, asdict(CONFIG), 50, 1, 1, SETTINGS)

    def state(self, job):
        with self.queue.connect() as db:
            return db.execute("SELECT state FROM jobs WHERE id=?", (job,)).fetchone()[0]

    def finish(self, job, lease):
        (self.queue.root / "results" / "done.pt").write_text("weights")
        self.queue.record_metrics(job, "s", lease, line(50))
        self.queue.complete(job, "s", lease, "done.pt")

    def test_no_plaintext_token_stays_on_the_main_pc(self):
        self.assertEqual(list((self.base / "sticks" / "issued").iterdir()), [])
        with self.assertRaises(ValueError):
            workergateway.create_stick(self.base, "s")  # name stays taken

    def test_only_announced_sticks_make_a_pool(self):
        self.assertIsNone(workergateway.StickPool.online(self.base))
        self.assertIsNone(workergateway.StickPool.online(None))
        self.queue.hello("s", {"system": "Linux"})
        self.assertIsInstance(workergateway.StickPool.online(self.base), workergateway.StickPool)

    def test_finished_stick_result_is_taken(self):
        job = self.offer()
        self.assertIsNone(self.offer())  # offered once per run folder
        spec = self.queue.claim("s")
        self.assertEqual((spec["id"], spec["training_settings"]), (job, SETTINGS))
        self.finish(job, spec["lease"])
        got = self.pool.collect(self.folder)
        self.assertEqual((got["worker"], got["result"].read_text()), ("s", "weights"))
        self.assertEqual(got["result"].parent, self.folder)  # copied here ...
        self.assertEqual(got["metrics"], [json.loads(line(50))])
        self.assertFalse((self.queue.root / "results" / "done.pt").exists())  # ... and purged
        self.assertIsNone(self.pool.collect(self.folder))  # taken once only

    def test_waits_while_a_stick_holds_the_lease(self):
        job = self.offer()
        spec = self.queue.claim("s")
        checks = []
        self.during_wait = lambda: len(self.ticks) == 3 and self.finish(job, spec["lease"])
        got = self.pool.collect(self.folder, lambda: checks.append(1))
        self.assertIn("result", got)
        self.assertEqual(len(checks), 3)

    def test_pulled_stick_continues_here_from_its_last_upload(self):
        job = self.offer()
        lease = self.queue.claim("s")["lease"]
        upload = self.root / "upload.pt"
        upload.write_text("step twenty")
        self.queue.record_progress(job, "s", lease, 20, "7" * 64, upload)
        self.queue.record_metrics(job, "s", lease, "\n".join(line(n, 2.0) for n in range(1, 26)))
        with self.queue.connect() as db:  # stick pulled: lease runs out
            db.execute("UPDATE jobs SET deadline=0 WHERE id=?", (job,))
        got = self.pool.collect(self.folder)
        self.assertEqual((got["step"], got["resume"].read_text()), (20, "step twenty"))
        self.assertEqual(got["resume"].parent, self.folder)
        self.assertEqual([m["step"] for m in got["metrics"]], list(range(1, 21)))
        self.assertEqual(self.state(job), "cancelled")  # no second stick redoes it
        self.assertIsNone(self.queue.claim("s"))
        self.assertIsNone(self.queue.partial(job))  # gateway copy dropped

    def test_a_stick_that_delivers_nothing_new_is_passed_over(self):
        job = self.offer()
        self.queue.claim("s")
        now = [0.0]
        self.during_wait = lambda: now.__setitem__(0, now[0] + 30)
        self.assertIsNone(self.pool.collect(self.folder, clock=lambda: now[0]))
        self.assertEqual(self.state(job), "cancelled")
        self.assertLessEqual(len(self.ticks), workergateway.STALL_SECONDS // 30 + 2)

    def test_run_folder_links_and_foreign_jobs_are_never_followed(self):
        """The run folder is writable by its sandboxed trainer (decision 16)."""
        job = self.offer()
        spec = self.queue.claim("s")
        self.finish(job, spec["lease"])
        victim = self.root / "owner-file.txt"
        victim.write_text("owner data")
        (self.folder / "stick-result.pt").symlink_to(victim)
        got = self.pool.collect(self.folder)
        self.assertEqual(victim.read_text(), "owner data")  # link replaced, not followed
        self.assertFalse(got["result"].is_symlink())
        sibling = self.root / "cycle" / "seed-2"
        sibling.mkdir()
        other = self.pool.offer(sibling, self.data, asdict(CONFIG), 50, 1, 1, SETTINGS)
        workergateway.write_marker(self.folder, {"job": other})  # rewritten marker
        self.assertIsNone(self.pool.collect(self.folder))
        self.pool.withdraw(self.folder)
        self.assertEqual(self.state(other), "queued")  # the sibling's job is untouched
        (sibling / "remote-job.json").unlink()
        (sibling / "remote-job.json").symlink_to(victim)
        self.assertTrue(workergateway.read_marker(sibling)["consumed"])

    def test_emergency_stop_halts_sticks_until_a_cycle_offers_again(self):
        job = self.offer()
        lease = self.queue.claim("s")["lease"]
        stop = self.base / "sticks" / "request.json"  # what emergency-stop.sh rewrites
        stop.write_text('{"desired":"stop"}\n')
        self.assertEqual(self.queue.renew(job, "s", lease)["desired"], "stop")
        with self.queue.connect() as db:  # lease ran out while stopped
            db.execute("UPDATE jobs SET deadline=0 WHERE id=?", (job,))
        self.assertIsNone(self.queue.claim("s"))
        sibling = self.root / "cycle" / "seed-2"
        self.pool.offer(sibling, self.data, asdict(CONFIG), 50, 1, 1, SETTINGS)
        self.assertEqual(json.loads(stop.read_text()), {"desired": "run"})
        self.assertIsNotNone(self.queue.claim("s"))

    def test_marker_of_an_unknown_job_never_blocks(self):
        self.folder.mkdir(parents=True)
        workergateway.write_marker(self.folder, {"job": "f" * 32})  # gateway was reset
        self.pool.withdraw(self.folder)
        self.assertIsNone(self.pool.collect(self.folder))
        self.assertTrue(workergateway.read_marker(self.folder)["consumed"])

    def test_job_is_claimable_only_once_its_marker_exists(self):
        from unittest.mock import patch

        with patch.object(workergateway, "write_marker", side_effect=OSError("power cut")):
            with self.assertRaises(OSError):
                self.offer()
        self.assertIsNone(self.queue.claim("s"))  # nothing runs that nobody collects
        job = self.offer()
        self.assertEqual(self.queue.claim("s")["id"], job)

    def test_torn_marker_never_blocks(self):
        self.folder.mkdir(parents=True)
        (self.folder / "remote-job.json").write_text('{"job": "ab')  # power loss
        self.assertIsNone(self.pool.collect(self.folder))
        self.pool.withdraw(self.folder)  # no error
        workergateway.abandon(self.folder)

    def test_finished_run_is_not_offered_again(self):
        (self.folder / "run").mkdir(parents=True)
        (self.folder / "run" / "step-000000050.pt").write_text("trained here")
        self.assertIsNone(self.offer())

    def test_unclaimed_job_is_withdrawn_and_trained_here(self):
        job = self.offer()
        self.assertIsNone(self.pool.collect(self.folder))
        self.assertEqual(self.state(job), "cancelled")
        self.assertIsNone(self.pool.collect(self.root / "never-offered"))

    def test_owner_stop_while_waiting_stops_the_stick(self):
        job = self.offer()
        spec = self.queue.claim("s")

        def stop():
            raise InterruptedError("owner stop")

        with self.assertRaises(InterruptedError):
            self.pool.collect(self.folder, stop)
        self.assertEqual(self.queue.renew(job, "s", spec["lease"]),
                         {"renewed": False, "desired": "stop"})


class SelfImproveOffloadTests(unittest.TestCase):
    """Training from sticks inside the cycle; evaluation stays on this PC."""

    def setUp(self):
        from ugin import selfimprove as si

        self.si = si
        self.temp = tempfile.TemporaryDirectory()
        self.home = Path(self.temp.name) / "si"
        si.initialize(self.home, level=1, steps=10, seeds=(1, 2), confirm_seeds=(3, 4))
        self.calls = []

    def tearDown(self):
        self.temp.cleanup()

    def bounded(self, home, operation, args, log, seconds, writable):
        args = [str(a) for a in args]
        self.calls.append((operation, args))
        if operation == "train":
            run = Path(args[args.index("--output") + 1])
            run.mkdir()
            first = 4 if "--resume" in args else 1
            (run / "metrics.jsonl").write_text("".join(
                json.dumps({"step": n, "train_nll": 1.0, "gradient_norm": 0.5}) + "\n"
                for n in range(first, 11)))
            (run / "step-000000010.pt").write_text("local")
        else:
            report = {"nll": 1.0, "exact": 1, "examples": 2, "domains": {}}
            Path(args[args.index("--output") + 1]).write_text(json.dumps(report))

    def run_with(self, remote):
        from unittest.mock import patch

        class Pool:
            def collect(self, folder, check):
                check()
                return remote

        folder = self.home / "cycles" / "c0001" / "candidates" / "x" / "seed-1"
        with patch.object(self.si, "_bounded", self.bounded):
            return self.si.train_and_evaluate(
                self.home, folder, self.si.DEFAULT_PROCEDURE, 1, ("validation",),
                time.monotonic() + 60, pool=Pool())

    def test_stick_result_is_evaluated_here(self):
        weights = Path(self.temp.name) / "remote.pt"
        weights.write_text("remote")
        sha = self.si.digest(weights)
        metrics = [{"step": n, "train_nll": 2.0, "gradient_norm": 2.0} for n in range(1, 11)]
        result = self.run_with({"result": weights, "metrics": metrics, "worker": "s",
                                "job": "a" * 32})
        self.assertEqual([op for op, _ in self.calls], ["evaluate"])
        self.assertEqual(result["stick"]["worker"], "s")
        self.assertEqual(result["checkpoint_sha256"], sha)
        self.assertEqual((len(result["curve"]), result["clipped_fraction"]), (10, 1.0))

    def test_unusable_stick_result_is_retrained_here(self):
        weights = Path(self.temp.name) / "remote.pt"
        weights.write_text("remote")
        folder = self.home / "cycles" / "c0001" / "candidates" / "x" / "seed-1"
        folder.mkdir(parents=True)
        (folder / "remote-job.json").write_text(json.dumps({"job": "c" * 32}))
        gappy = [{"step": n, "train_nll": 2.0, "gradient_norm": 2.0} for n in (1, 2, 5)]
        result = self.run_with({"result": weights, "metrics": gappy, "worker": "s",
                                "job": "c" * 32})
        self.assertEqual([op for op, _ in self.calls], ["train", "evaluate"])
        self.assertNotIn("stick", result)
        self.assertNotIn("failed", result)
        self.assertTrue(json.loads((folder / "remote-job.json").read_text())["abandoned"])

    def test_later_failures_of_a_verified_stick_run_are_ordinary_failures(self):
        weights = Path(self.temp.name) / "remote.pt"
        weights.write_text("remote")
        metrics = [{"step": n, "train_nll": 2.0, "gradient_norm": 2.0} for n in range(1, 11)]
        self.run_with({"result": weights, "metrics": metrics, "worker": "s", "job": "a" * 32})
        folder = self.home / "cycles" / "c0001" / "candidates" / "x" / "seed-1"
        self.assertTrue(si_read(folder / "stick.json")["verified"])
        real = self.bounded

        def broken(home, operation, args, *rest):
            if "sealed" in map(str, args):
                raise RuntimeError("evaluator crashed")
            return real(home, operation, args, *rest)

        self.bounded = broken
        from unittest.mock import patch

        with patch.object(self.si, "_bounded", self.bounded):
            result = self.si.train_and_evaluate(
                self.home, folder, self.si.DEFAULT_PROCEDURE, 1, ("validation", "sealed"),
                time.monotonic() + 60)
        self.assertIn("failed", result)  # not discarded and retrained
        self.assertTrue((folder / "run" / "step-000000010.pt").exists())
        self.assertNotIn("train", [op for op, _ in self.calls])

    def test_memory_limit_on_a_stick_run_is_no_failure_and_keeps_the_stick_work(self):
        # Decision 14: a RAM limit here is neither the stick's fault nor a result.
        from unittest.mock import patch

        from ugin.resourceguard import ResourceDeferred

        weights = Path(self.temp.name) / "remote.pt"
        weights.write_text("remote")
        metrics = [{"step": n, "train_nll": 2.0, "gradient_norm": 2.0} for n in range(1, 11)]
        real = self.bounded

        def busy(home, operation, args, *rest):
            if operation == "evaluate":
                raise ResourceDeferred("memory_oom", "busy machine")
            return real(home, operation, args, *rest)

        self.bounded = busy
        with self.assertRaises(self.si.ResourceLimited):
            self.run_with({"result": weights, "metrics": metrics, "worker": "s",
                           "job": "e" * 32})
        folder = self.home / "cycles" / "c0001" / "candidates" / "x" / "seed-1"
        self.assertFalse((folder / "result.json").exists())
        self.assertTrue((folder / "run" / "step-000000010.pt").exists())
        self.assertTrue((folder / "stick.json").exists())  # not abandoned
        self.bounded = real
        with patch.object(self.si, "_bounded", self.bounded):
            result = self.si.train_and_evaluate(
                self.home, folder, self.si.DEFAULT_PROCEDURE, 1, ("validation",),
                time.monotonic() + 60)
        self.assertNotIn("failed", result)
        self.assertEqual(result["stick"]["worker"], "s")
        self.assertNotIn("train", [op for op, _ in self.calls])

    def test_failing_resume_point_falls_back_to_training_from_scratch(self):
        partial = Path(self.temp.name) / "partial.pt"
        partial.write_text("step 3")
        metrics = [{"step": n, "train_nll": 3.0, "gradient_norm": 2.0} for n in range(1, 4)]
        real = self.bounded

        def picky(home, operation, args, *rest):
            if operation == "train" and "--resume" in map(str, args):
                self.calls.append(("rejected", []))
                raise RuntimeError("Resume requires matching training settings")
            return real(home, operation, args, *rest)

        self.bounded = picky
        result = self.run_with({"resume": partial, "step": 3, "metrics": metrics,
                                "worker": "s", "job": "d" * 32})
        self.assertEqual([op for op, _ in self.calls], ["rejected", "train", "evaluate"])
        self.assertEqual(result["curve"], [1.0] * 10)  # nothing of the stick's curve
        self.assertNotIn("failed", result)

    def test_takeover_resumes_here_and_keeps_the_whole_curve(self):
        partial = Path(self.temp.name) / "partial.pt"
        partial.write_text("step 3")
        metrics = [{"step": n, "train_nll": 3.0, "gradient_norm": 2.0} for n in range(1, 4)]
        result = self.run_with({"resume": partial, "step": 3, "metrics": metrics,
                                "worker": "s", "job": "b" * 32})
        operation, args = self.calls[0]
        self.assertEqual((operation, args[args.index("--resume") + 1]), ("train", str(partial)))
        self.assertEqual(result["curve"], [3.0] * 3 + [1.0] * 7)
        self.assertEqual(result["stick"]["resumed_at_step"], 3)

    def test_cycle_offers_runs_from_the_end_and_never_confirmation(self):
        from unittest.mock import patch

        from test_selfimprove021 import synthetic_runner

        offered, withdrawn = [], []

        class Pool:
            def __init__(self, base=None):
                pass

            @classmethod
            def online(cls, base):
                return cls()

            def offer(self, folder, **job):
                offered.append(Path(folder).relative_to(home_cycles))
                Path(folder).mkdir(parents=True, exist_ok=True)
                (Path(folder) / "remote-job.json").write_text(json.dumps({"job": "e" * 32}))

            def withdraw(self, folder):
                withdrawn.append(Path(folder).relative_to(home_cycles))

        (Path(self.temp.name) / "sticks").mkdir()  # a gateway exists
        home_cycles = self.home / "cycles" / "c0001"
        with patch.object(self.si, "train_and_evaluate", synthetic_runner([])), \
                patch.object(workergateway, "StickPool", Pool):
            log = self.si.run_cycle(self.home, max_seconds=600, sticks=self.temp.name)
        self.assertTrue(log["sticks_online"])
        self.assertEqual(offered[0], Path("reference/seed-2"))
        candidates = [p for p in offered if p.parts[0] == "candidates"]
        hypotheses = [h["candidate_id"] for h in log["hypotheses"]]
        expected = [Path("candidates", h, f"seed-{s}") for h in hypotheses for s in (1, 2)]
        self.assertEqual(candidates, list(reversed(expected[1:])))
        self.assertFalse([p for p in offered if "confirm" in p.parts])
        self.assertEqual(withdrawn, [])
        # Owner stop: every offered run without a result is withdrawn.
        with patch.object(self.si, "train_and_evaluate", synthetic_runner([], stop_after=0)), \
                patch.object(workergateway, "StickPool", Pool):
            home_cycles = self.home / "cycles" / "c0002"
            log = self.si.run_cycle(self.home, max_seconds=600, sticks=self.temp.name)
        self.assertIn("stopped", log)
        self.assertEqual(withdrawn, [Path("reference/seed-2")])
        # Any other abort (Ctrl+C, crash) withdraws them as well.
        withdrawn.clear()

        def crash(*args, **kwargs):
            raise KeyboardInterrupt

        with patch.object(self.si, "train_and_evaluate", crash), \
                patch.object(workergateway, "StickPool", Pool):
            with self.assertRaises(KeyboardInterrupt):
                self.si.run_cycle(self.home, max_seconds=600, sticks=self.temp.name)
        self.assertEqual(withdrawn, [Path("reference/seed-2")])
        # Continued without sticks (--no-sticks): its open jobs are withdrawn too.
        withdrawn.clear()
        with patch.object(self.si, "train_and_evaluate", synthetic_runner([], stop_after=0)), \
                patch.object(workergateway, "StickPool", Pool):
            self.si.run_cycle(self.home, max_seconds=600, sticks=self.temp.name, offload=False)
        self.assertEqual(withdrawn[:1], [Path("reference/seed-2")])


@unittest.skipUnless(TORCH, "torch required")
class ValidationTests(unittest.TestCase):
    def test_only_checkpoints_of_this_job_are_accepted(self):
        import zipfile

        import torch

        from ugin.modeltypes import build_model
        from ugin.trainsettings import checkpoint_settings

        model = build_model(CONFIG)
        optimizer = torch.optim.AdamW(model.parameters())
        weights = model.state_dict()
        spec = {"config": asdict(CONFIG), "data_sha256": "a" * 64, "batch": 2,
                "accumulate": 1, "steps": 5, "training_settings": SETTINGS}
        good = {"schema": 1, "step": 3, "config": asdict(CONFIG), "data_sha256": "a" * 64,
                "settings": checkpoint_settings(SETTINGS, 2, 1),
                "optimizer": optimizer.state_dict(), "model": weights}
        broken = {**weights, next(iter(weights)): torch.full_like(next(iter(weights.values())),
                                                                   float("nan"))}
        wrong_shape = {**weights, next(iter(weights)): torch.zeros(3)}
        missing = dict(list(weights.items())[1:])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "p.pt"
            torch.save(good, path)
            workergateway.validate_progress(path, spec, 3)
            for change in ({"step": 4}, {"data_sha256": "b" * 64}, {"optimizer": None},
                           {"optimizer": 0}, {"schema": 9}, {"model": {}},
                           {"model": broken}, {"model": wrong_shape}, {"model": missing},
                           {"settings": checkpoint_settings(SETTINGS | {"lr": 0.002}, 2, 1)},
                           {"config": asdict(CONFIG) | {"width": 32}}):
                torch.save(good | change, path)
                with self.assertRaises(ValueError, msg=str(list(change))):
                    workergateway.validate_progress(path, spec, 3)
            # A compressed archive could expand in memory: refused before loading.
            torch.save(good, path)
            packed = Path(temp) / "packed.pt"
            with zipfile.ZipFile(path) as source, \
                    zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as target:
                for entry in source.infolist():
                    target.writestr(entry.filename, source.read(entry))
            with self.assertRaises(ValueError):
                workergateway.validate_progress(packed, spec, 3)
            from unittest.mock import patch

            with patch.object(workergateway, "upload_limit", return_value=1024), \
                    self.assertRaises(ValueError):  # bigger than the model allows
                workergateway.validate_progress(path, spec, 3)
            path.write_bytes(b"not a checkpoint")
            with self.assertRaises(ValueError):
                workergateway.validate_progress(path, spec, 3)


@unittest.skipUnless(os.name == "posix", "POSIX guard")
class WatchdogTests(unittest.TestCase):
    def test_guard_kills_frozen_trainer_group_when_worker_vanishes(self):
        """The macOS guard, exercised on this POSIX host."""
        worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        code = (
            "import os, signal, sys, time\n"
            "from ugin.posixworkerchild import watchdog\n"
            f"watchdog({worker.pid}, os.getpgrp(), interval=0.2)\n"
            "time.sleep(60)\n"
        )
        trainer = subprocess.Popen([sys.executable, "-c", code], start_new_session=True,
                                   env=os.environ | {"PYTHONPATH": str(Path.cwd())})
        try:
            time.sleep(1)
            os.killpg(trainer.pid, signal.SIGSTOP)  # throttle froze the trainer
            worker.kill()
            worker.wait()
            self.assertEqual(trainer.wait(timeout=10), -signal.SIGKILL)
        finally:
            for process in (worker, trainer):
                if process.poll() is None:
                    process.kill()

    def test_guard_kills_trainer_when_worker_is_already_gone_or_foreign(self):
        """Worker died before the guard started (parent is init/launchd, PID 1)
        or its PID now belongs to another user (kill(pid, 0) -> EPERM)."""
        foreign = [1] + [pid for pid in (2,) if Path(f"/proc/{pid}").exists()
                         and Path(f"/proc/{pid}").stat().st_uid == 0 and os.getuid()]
        for worker in foreign:
            code = (
                "import os, time\n"
                "from ugin.posixworkerchild import watchdog\n"
                f"watchdog({worker}, os.getpgrp(), interval=0.2)\n"
                "time.sleep(60)\n"
            )
            trainer = subprocess.Popen([sys.executable, "-c", code], start_new_session=True,
                                       env=os.environ | {"PYTHONPATH": str(Path.cwd())})
            try:
                with self.subTest(worker=worker):
                    self.assertEqual(trainer.wait(timeout=10), -signal.SIGKILL)
            finally:
                if trainer.poll() is None:
                    trainer.kill()


@unittest.skipUnless(OPENSSL, "openssl required")
class BuilderTests(unittest.TestCase):
    def test_stick_folder_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "cache" / "linux-x86_64" / "python" / "bin"
            cache.mkdir(parents=True)
            (cache / "python3").write_text("#!/bin/sh\n")
            with self.assertRaises(ValueError):
                stickbuilder.build(root / "base", "x", root / "usb0", ["http://10.0.0.1:8444"])
            summary = stickbuilder.build(root / "base", "freund-1", root / "usb",
                                         ["https://10.0.0.1:8444"], root / "cache")
            stick = Path(summary["stick"])
            self.assertEqual(summary["runtimes"], ["linux-x86_64"])
            self.assertIn("windows-amd64", summary["missing_runtimes"])
            self.assertNotIn("token", json.dumps(summary))
            config = json.loads((stick / "config/stick.json").read_text())
            self.assertEqual(set(config), {"worker", "token", "coordinators", "certificate"})
            self.assertEqual((stick / "config/stick.json").stat().st_mode & 0o777, 0o600)
            q = workergateway.queue(root / "base")
            self.assertTrue(q.authenticate("freund-1", config["token"]))
            self.assertEqual((stick / "config/coordinator.pem").read_bytes(),
                             (root / "base/web/cert.pem").read_bytes())
            for name in ("start-linux.sh", "start-macos.command"):
                self.assertTrue(os.access(stick / name, os.X_OK))
            self.assertIn(b"\r\n", (stick / "start-windows.bat").read_bytes())
            self.assertTrue((stick / "app/ugin/stickworker.py").is_file())
            self.assertTrue((stick / "runtime/linux-x86_64/python/bin/python3").is_file())
            self.assertIn("abgezogen", (stick / "LIESMICH.txt").read_text())
            with self.assertRaises(ValueError):  # never overwrite an existing stick
                stickbuilder.build(root / "base", "freund-2", root / "usb",
                                   ["https://10.0.0.1:8444"])

    @unittest.skipUnless(os.name == "posix" and TORCH, "POSIX shell and torch")
    def test_linux_start_script_runs_the_stick_app_with_its_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = root / "cache" / "linux-x86_64" / "python" / "bin"
            runtime.mkdir(parents=True)
            (runtime / "python3").symlink_to(sys.executable)  # runtimes ship symlinks
            summary = stickbuilder.build(root / "base", "probe", root / "usb",
                                         ["https://127.0.0.1:9"], root / "cache")
            stick = Path(summary["stick"])
            self.assertFalse((stick / "runtime/linux-x86_64/python/bin/python3").is_symlink())
            process = subprocess.Popen(
                ["sh", "start-linux.sh"], cwd=stick, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, start_new_session=True,
                env={"PATH": "/usr/bin:/bin", "TMPDIR": temp, "HOME": temp})
            try:
                lines = []
                for line in process.stdout:
                    lines.append(line)
                    if "Pause wegen" in line:
                        break
            finally:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                process.stdout.close()
            text = "".join(lines)
            self.assertIn("UGIN nicht erreichbar", text)  # the stick's own app ran
            self.assertIn("ugin-stick-probe", text)

    def test_address_and_app_refresh_on_a_built_stick(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            stick = Path(stickbuilder.build(root / "base", "friend", root / "usb",
                                            ["https://10.0.0.1:8444"])["stick"])
            token = json.loads((stick / "config/stick.json").read_text())["token"]
            for bad in ("http://x.ts.net", "https://user:pw@x.ts.net", "https://x.ts.net/path"):
                with self.assertRaises(ValueError):
                    stickbuilder.add_address(stick, bad)
            stickbuilder.add_address(stick, "https://pc.tail1234.ts.net")
            stickbuilder.add_address(stick, "https://pc.tail1234.ts.net")  # once only
            config = json.loads((stick / "config/stick.json").read_text())
            self.assertEqual(config["public_coordinators"], ["https://pc.tail1234.ts.net"])
            self.assertEqual(config["token"], token)  # same key
            (stick / "app/ugin/stale.py").write_text("old")
            result = stickbuilder.refresh_app(stick)
            self.assertFalse((stick / "app/ugin/stale.py").exists())
            self.assertEqual(result["trainer"], modelnet.trainer_fingerprint())
            with self.assertRaises(ValueError):
                stickbuilder.refresh_app(root)

    def test_last_working_address_is_tried_first(self):
        from unittest.mock import patch

        tried = []

        class Fake:
            def __init__(self, url):
                self.url = url

            def request(self, *args, **kwargs):
                tried.append(self.url)
                if "10.0.0.1" in self.url:
                    raise OSError("not at home")

        config = {"worker": "w", "token": "t", "certificate": "c.pem",
                  "coordinators": ["https://10.0.0.1:8444"],
                  "public_coordinators": ["https://pc.tail1234.ts.net"]}
        with patch.object(stickworker, "pinned_client", lambda url, *a: Fake(url)), \
                patch.object(stickworker, "public_client", lambda url, *a: Fake(url)):
            _, url = stickworker.connect(config, Path("."))
            self.assertEqual(url, "https://pc.tail1234.ts.net")
            tried.clear()
            stickworker.connect(config, Path("."), prefer=url)
            self.assertEqual(tried, ["https://pc.tail1234.ts.net"])

    def test_host_info_carries_no_names(self):
        info = json.dumps(stickworker.host_info())
        import getpass
        import socket

        self.assertNotIn(socket.gethostname(), info)
        self.assertNotIn(getpass.getuser(), info)


@unittest.skipUnless(TORCH and OPENSSL and sys.platform == "linux", "torch, openssl, Linux")
class PulledStickTests(unittest.TestCase):
    # Each upload is checked in a sandboxed child (~10 s); the job must outlast
    # several such cycles to be interrupted mid-run (~26 steps/s on CPU).
    STEPS = 3000

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.base = self.root / "UGINDATA"
        self.data = dataset(self.root)
        self.queue = Queue(workergateway.gateway_home(self.base), lease_seconds=10)
        from ugin.webportal import make_certificate, portal_home

        cert, key = make_certificate(portal_home(self.base))
        self.server = modelnet.make_server(
            self.queue, "127.0.0.1", 0, str(cert), str(key),
            validate_progress=workergateway.validate_progress)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        url = f"https://127.0.0.1:{self.server.server_port}"
        self.sticks = {}
        for name in ("stick-a", "stick-b"):
            stick = Path(stickbuilder.build(self.base, name, self.root / f"usb-{name}",
                                            [url])["stick"])
            config = stick / "config/stick.json"
            config.write_text(json.dumps(json.loads(config.read_text())
                                         | {"stream_seconds": 1, "idle_seconds": 1}))
            self.sticks[name] = stick
        self.processes = []

    def tearDown(self):
        for process in self.processes:
            if process.poll() is None:
                process.kill()
                process.wait()
        for pid in self.leftovers():
            os.kill(pid, signal.SIGKILL)
        self.server.shutdown()
        self.server.server_close()
        self.temp.cleanup()

    def start(self, name, *extra):
        pc = self.root / f"pc-{name}"  # the friend's temp folder
        pc.mkdir(exist_ok=True)
        stick = self.sticks[name]
        env = os.environ | {"TMPDIR": str(pc), "PYTHONPATH": str(stick / "app"),
                            "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
        log = (self.root / f"{name}-{len(self.processes)}.log").open("w")
        process = subprocess.Popen(
            [sys.executable, "-m", "ugin.stickworker", "--config", "config/stick.json", *extra],
            cwd=stick, env=env, stdout=log, stderr=subprocess.STDOUT)
        log.close()
        self.processes.append(process)
        return process

    def leftovers(self):
        """Processes still working in a friend's temp folder."""
        marker = str(self.root / "pc-").encode()
        found = []
        for entry in Path("/proc").iterdir():
            if entry.name.isdigit():
                try:
                    if marker in (entry / "cmdline").read_bytes():
                        found.append(int(entry.name))
                except OSError:
                    pass
        return found

    def state(self, job):
        with self.queue.connect() as db:
            return db.execute("SELECT state,worker,result FROM jobs WHERE id=?",
                              (job,)).fetchone()

    def step(self, job):
        partial = self.queue.partial(job)
        return partial["step"] if partial else 0

    def test_pulled_stick_loses_nothing(self):
        import torch

        job = self.queue.submit(self.data, asdict(CONFIG), self.STEPS, batch=2)
        # 1. Ctrl+C on stick A: the job is handed back at once, progress kept.
        a = self.start("stick-a")
        first = wait_for(lambda: self.step(job), 180, "first streamed checkpoint")
        a.send_signal(signal.SIGINT)
        self.assertEqual(a.wait(60), 0)
        self.assertEqual(self.state(job)[0], "queued")
        released = self.step(job)
        self.assertGreaterEqual(released, first)
        self.assertEqual(list((self.root / "pc-stick-a").glob("ugin-stick-stick-a*")), [])
        self.assertEqual(self.leftovers(), [])
        # 2. Stick A again, resumes, then is pulled: no clean-up at all.
        a = self.start("stick-a")
        wait_for(lambda: self.step(job) > released, 180, "progress after resume")
        self.assertEqual(self.state(job)[:2], ("leased", "stick-a"))
        self.assertTrue(self.leftovers())  # its trainer is running
        a.kill()
        a.wait()
        wait_for(lambda: not self.leftovers(), 10, "trainer dying with its worker")
        pulled = self.step(job)
        self.assertLess(pulled, self.STEPS)
        # 3. Stick B takes over after the lease runs out and finishes.
        b = self.start("stick-b", "--max-jobs", "1")
        self.assertEqual(b.wait(600), 0)
        state, worker, result = self.state(job)
        self.assertEqual((state, worker), ("completed", "stick-b"))
        # 4. Reference: the same job without any interruption.
        reference = self.queue.submit(self.data, asdict(CONFIG), self.STEPS, batch=2)
        b = self.start("stick-b", "--max-jobs", "1")
        self.assertEqual(b.wait(600), 0)
        self.assertEqual(self.state(reference)[0], "completed")
        results = self.queue.root / "results"
        got = torch.load(results / result, map_location="cpu", weights_only=True)
        want = torch.load(results / self.state(reference)[2], map_location="cpu",
                          weights_only=True)
        self.assertEqual(got["step"], self.STEPS)
        for name, tensor in want["model"].items():
            self.assertTrue(torch.equal(got["model"][name], tensor), name)
        for key, values in want["optimizer"]["state"].items():
            for field, tensor in values.items():
                self.assertTrue(torch.equal(got["optimizer"]["state"][key][field], tensor))
        self.assertTrue(torch.equal(got["sampler_rng"], want["sampler_rng"]))
        curve = self.queue.metrics(job)
        self.assertEqual([m["step"] for m in curve], list(range(1, self.STEPS + 1)))
        self.assertEqual([m["train_nll"] for m in curve],
                         [m["train_nll"] for m in self.queue.metrics(reference)])
        self.assertEqual(self.leftovers(), [])
        print(f"\n[sticks] first={first} released={released} pulled={pulled} "
              f"steps={self.STEPS}", file=sys.stderr)


if __name__ == "__main__":
    unittest.main()

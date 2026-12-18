"""Explicit owner-operated training queue. Workers never control the main agent.

Only fixed training jobs, assigned datasets and quarantined result uploads cross
this interface. This service is not an autonomous UGIN network/USD permission.
"""

import argparse
import contextlib
import hashlib
import hmac
import http.client
import json
import math
import os
import re
import secrets
import shutil
import socket
import sqlite3
import ssl
import sys
import tempfile
import threading
import time
import urllib.parse
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .modeldata import file_digest
from .netguard import GuardedHandler, GuardedServer, deadline
from .portable import initialize

LEASE_SECONDS = 120
MAX_RESULT = 2 * 1024**3


def write_private(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, indent=2)


MAX_HELLO = 4096
MAX_METRICS = 2 * 1024**2
# A worker that handed a job back this often (or just now) is not given it
# again; other workers and the owner's local fallback still can take it.
MAX_RELEASES = 3
RELEASE_BACKOFF = 60
# A streaming worker keeps a job through brief network blips shorter than this.
RENEW_TOLERANCE = 15
HELLO_FIELDS = {"system", "release", "machine", "python", "cpus", "ram_bytes", "torch", "gpu"}


class Queue:
    def __init__(self, home, lease_seconds=LEASE_SECONDS):
        if not 10 <= lease_seconds <= 3600:
            raise ValueError("Lease must be 10 to 3600 seconds")
        self.lease_seconds = lease_seconds
        self.home = initialize(home)
        self.root = self.home / "network"
        with contextlib.suppress(FileExistsError):  # what the emergency stop rewrites
            with open(self.home / "request.json", "x") as stream:
                stream.write('{"desired":"run"}\n')
        for name in ("datasets", "results", "credentials", "initializers"):
            (self.root / name).mkdir(exist_ok=True)
        self.path = self.root / "queue.sqlite"
        with self.connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, spec TEXT, state TEXT, worker TEXT, lease TEXT, deadline REAL, result TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS job_controls (job TEXT PRIMARY KEY, desired TEXT NOT NULL CHECK(desired IN ('run','pause','stop')))"
            )
            # One durable approval request maps to at most one job. The binding
            # is written in the same transaction as the job row, so a missing
            # binding proves that no job was ever inserted for that request.
            db.execute(
                "CREATE TABLE IF NOT EXISTS job_requests (request TEXT PRIMARY KEY, job TEXT UNIQUE NOT NULL)"
            )
            # Streaming workers: announced hosts and the latest uploaded state.
            db.execute(
                "CREATE TABLE IF NOT EXISTS worker_hosts (worker TEXT PRIMARY KEY, info TEXT NOT NULL, seen REAL NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS job_progress (job TEXT PRIMARY KEY, step INTEGER NOT NULL, sha TEXT NOT NULL, file TEXT NOT NULL, worker TEXT NOT NULL, updated REAL NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS job_metrics (job TEXT PRIMARY KEY, lines TEXT NOT NULL, updated REAL NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS worker_releases (job TEXT NOT NULL, worker TEXT NOT NULL, releases INTEGER NOT NULL, last REAL NOT NULL, PRIMARY KEY (job, worker))"
            )
            # Every worker whose uploads a job's current state builds on.
            db.execute(
                "CREATE TABLE IF NOT EXISTS job_contributors (job TEXT NOT NULL, worker TEXT NOT NULL, PRIMARY KEY (job, worker))"
            )

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def add_worker(self, name, destination):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise ValueError("Invalid worker name")
        token = secrets.token_urlsafe(32)
        record = self.root / "credentials" / f"{name}.json"
        # Individual token files permit revocation without modifying other workers.
        write_private(record, {"sha256": hashlib.sha256(token.encode()).hexdigest()})
        try:
            write_private(destination, {"worker": name, "token": token})
        except BaseException:
            record.unlink()
            raise

    def authenticate(self, name, token):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            return False
        try:
            expected = json.loads(
                (self.root / "credentials" / f"{name}.json").read_text()
            )["sha256"]
        except FileNotFoundError:
            return False
        return hmac.compare_digest(expected, hashlib.sha256(token.encode()).hexdigest())

    def submit(
        self,
        dataset,
        config,
        steps,
        batch=1,
        accumulate=1,
        initialize_bundle=None,
        allowed_worker=None,
        approved_payload=None,
        training_settings=None,
        request=None,
        publish=True,
    ):
        """Insert a job; ``publish=False`` keeps it unclaimable as ``prepared``.

        With ``request`` the job is bound to exactly that approval request and a
        repeated submit returns the existing job instead of creating another.
        """
        from .trainsettings import validate

        if request is not None:
            if not isinstance(request, str) or not re.fullmatch(
                r"[0-9a-f]{32}", request
            ):
                raise ValueError("Invalid approval request binding")
            existing = self.job_for_request(request)
            if existing is not None:
                return existing

        if training_settings is not None:
            training_settings = validate(training_settings)
        if (
            approved_payload is not None
            and approved_payload.get("training_settings") != training_settings
        ):
            raise ValueError("Training settings differ from USD approval")
        # Import torch only for owner validation; the HTTP handler does not load results.
        from .modeldata import Dataset
        from .modeltypes import configuration

        if allowed_worker is not None and (
            not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", allowed_worker)
            or not (self.root / "credentials" / f"{allowed_worker}.json").is_file()
        ):
            raise ValueError("Approved worker must already be registered")
        cfg = configuration(config)
        cfg.validate()
        config = asdict(cfg)
        if any(type(v) is not int or v <= 0 for v in (steps, batch, accumulate)):
            raise ValueError("Invalid job counts")
        for split in ("train", "validation", "sealed"):
            data = Dataset(dataset, split, cfg.context)
            data.close()
        sha = file_digest(dataset)
        if approved_payload is not None and sha != approved_payload["data_sha256"]:
            raise ValueError("Dataset differs from USD approval")
        target = self.root / "datasets" / f"{sha}.sqlite"
        if not target.exists():
            fd, temporary = tempfile.mkstemp(dir=target.parent)
            os.close(fd)
            try:
                shutil.copyfile(dataset, temporary)
                if file_digest(temporary) != sha:
                    raise ValueError("Dataset changed while copying")
                os.replace(temporary, target)
            finally:
                Path(temporary).unlink(missing_ok=True)
        initializer_sha = None
        if initialize_bundle is not None:
            from .modelbundle import inspect_bundle

            metadata, _ = inspect_bundle(initialize_bundle, cfg.parameters())
            if metadata["config"] != config:
                raise ValueError("Initialization model differs from job architecture")
            initializer_sha = file_digest(initialize_bundle)
            destination = self.root / "initializers" / (initializer_sha + ".npz")
            if not destination.exists():
                fd, temporary = tempfile.mkstemp(dir=destination.parent)
                os.close(fd)
                try:
                    shutil.copyfile(initialize_bundle, temporary)
                    if file_digest(temporary) != initializer_sha:
                        raise ValueError("Initializer changed during copy")
                    os.replace(temporary, destination)
                finally:
                    Path(temporary).unlink(missing_ok=True)
        if (
            approved_payload is not None
            and initializer_sha != approved_payload["initialize_sha256"]
        ):
            raise ValueError("Initializer differs from USD approval")
        job = secrets.token_hex(16)
        spec = {
            "id": job,
            "data_sha256": sha,
            "config": config,
            "steps": steps,
            "batch": batch,
            "accumulate": accumulate,
            "initialize_sha256": initializer_sha,
            "allowed_worker": allowed_worker,
        }
        if training_settings is not None:
            spec["training_settings"] = training_settings
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if request is not None:
                row = db.execute(
                    "SELECT job FROM job_requests WHERE request=?", (request,)
                ).fetchone()
                if row:
                    return row[0]
            db.execute(
                "INSERT INTO jobs VALUES (?,?,?,NULL,NULL,0,NULL)",
                (job, json.dumps(spec), "queued" if publish else "prepared"),
            )
            if request is not None:
                db.execute("INSERT INTO job_requests VALUES (?,?)", (request, job))
        return job

    def job_for_request(self, request):
        with self.connect() as db:
            row = db.execute(
                "SELECT job FROM job_requests WHERE request=?", (request,)
            ).fetchone()
        return row[0] if row else None

    def unbound_jobs(self):
        """Live jobs without request binding (created before bindings existed)."""
        with self.connect() as db:
            return [
                (row[0], json.loads(row[1]))
                for row in db.execute(
                    "SELECT id,spec FROM jobs WHERE state IN ('prepared','queued','leased') AND id NOT IN (SELECT job FROM job_requests)"
                )
            ]

    def publish(self, job):
        """Make a prepared job claimable unless the owner already stopped it."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state FROM jobs WHERE id=?", (job,)).fetchone()
            if not row:
                raise ValueError("Unknown worker job")
            if row[0] == "prepared":
                db.execute("UPDATE jobs SET state='queued' WHERE id=?", (job,))
                return "queued"
            return row[0]

    def halted(self):
        """The emergency stop set ``request.json`` beside the queue to stop:
        nothing is handed out and running workers are told to stop until the
        owner starts work again."""
        try:
            return json.loads((self.home / "request.json").read_text()).get("desired") == "stop"
        except (OSError, ValueError, AttributeError):
            return False

    def claim(self, worker):
        if self.halted():
            return None
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            candidates = db.execute(
                "SELECT id,spec FROM jobs WHERE (state='queued' OR (state='leased' AND deadline<?)) AND NOT EXISTS (SELECT 1 FROM job_controls WHERE job=jobs.id AND desired IN ('pause','stop')) AND NOT EXISTS (SELECT 1 FROM worker_releases WHERE job=jobs.id AND worker=? AND (releases>=? OR last>?)) ORDER BY rowid",
                (now, worker, MAX_RELEASES, now - RELEASE_BACKOFF),
            )
            row = next(
                (
                    r
                    for r in candidates
                    if json.loads(r[1]).get("allowed_worker") in (None, worker)
                ),
                None,
            )
            if not row:
                return None
            lease = secrets.token_hex(32)
            db.execute(
                "UPDATE jobs SET state='leased',worker=?,lease=?,deadline=? WHERE id=?",
                (worker, lease, time.time() + self.lease_seconds, row[0]),
            )
            spec = json.loads(row[1]) | {"lease": lease}
            progress = db.execute(
                "SELECT step,sha FROM job_progress WHERE job=?", (row[0],)
            ).fetchone()
            if progress:
                # A previous worker vanished: continue from its last upload.
                spec["resume"] = {"step": progress[0], "sha256": progress[1]}
            return spec

    def control(self, job, desired):
        """Owner-side control only; the worker HTTP API cannot grant this authority."""
        if (
            not isinstance(job, str)
            or not re.fullmatch(r"[0-9a-f]{32}", job)
            or desired not in ("run", "pause", "stop")
        ):
            raise ValueError("Invalid bounded worker control")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state FROM jobs WHERE id=?", (job,)).fetchone()
            if not row:
                raise ValueError("Unknown worker job")
            state = row[0]
            if state not in ("prepared", "queued", "leased"):
                if desired != "stop":
                    raise ValueError("Terminal worker job cannot be resumed")
                return {"job": job, "desired": "stop", "state": state}
            db.execute(
                "INSERT INTO job_controls VALUES (?,?) ON CONFLICT(job) DO UPDATE SET desired=excluded.desired",
                (job, desired),
            )
            if desired == "stop":
                state = "cancelled"
                db.execute("UPDATE jobs SET state='cancelled' WHERE id=?", (job,))
            return {"job": job, "desired": desired, "state": state}

    def assigned(self, job, worker, lease):
        with self.connect() as db:
            row = db.execute(
                "SELECT spec FROM jobs WHERE id=? AND state='leased' AND worker=? AND lease=? AND deadline>?",
                (job, worker, lease, time.time()),
            ).fetchone()
        if not row:
            raise PermissionError("No current assignment")
        return json.loads(row[0])

    def renew(self, job, worker, lease):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT state,COALESCE((SELECT desired FROM job_controls WHERE job=jobs.id),'run') FROM jobs WHERE id=? AND worker=? AND lease=? AND deadline>?",
                (job, worker, lease, time.time()),
            ).fetchone()
            if row and row == ("cancelled", "stop"):
                # Only the original, still unexpired assignment may learn that
                # it was stopped. Data/result routes remain denied immediately.
                return {"renewed": False, "desired": "stop"}
            if not row or row[0] != "leased" or row[1] not in ("run", "pause"):
                raise PermissionError("Assignment expired or cancelled")
            cursor = db.execute(
                "UPDATE jobs SET deadline=? WHERE id=? AND state='leased' AND worker=? AND lease=? AND deadline>?",
                (time.time() + self.lease_seconds, job, worker, lease, time.time()),
            )
            if cursor.rowcount != 1:
                raise PermissionError("Assignment expired or cancelled")
            db.execute("UPDATE worker_hosts SET seen=? WHERE worker=?", (time.time(), worker))
            return {"renewed": True, "desired": "stop" if self.halted() else row[1]}

    def hello(self, worker, info):
        """A worker announces its host (OS, CPUs, RAM, GPU); no authority.

        Only known fields with plain values are kept: the text is shown in
        the owner's portal and must not carry markup or odd types."""
        if not isinstance(info, dict) or len(json.dumps(info)) > MAX_HELLO:
            raise ValueError("Invalid worker host description")
        info = {
            key: value for key, value in info.items()
            if key in HELLO_FIELDS and (
                value is None
                or (type(value) is int and 0 <= value < 2**50)
                or (isinstance(value, str) and re.fullmatch(r"[\w .,:+()/-]{0,100}", value)))
        }
        text = json.dumps(info, sort_keys=True)
        with self.connect() as db:
            db.execute(
                "INSERT INTO worker_hosts VALUES (?,?,?) ON CONFLICT(worker) DO UPDATE SET info=excluded.info, seen=excluded.seen",
                (worker, text, time.time()),
            )
        return {"hello": worker, "lease_seconds": self.lease_seconds}

    def record_progress(self, job, worker, lease, step, sha, temporary):
        """Keep only the newest uploaded checkpoint of a running assignment."""
        spec = self.assigned(job, worker, lease)
        if type(step) is not int or not 0 < step < spec["steps"]:
            raise ValueError("Progress step outside the job")
        folder = self.root / "results" / "partial"
        folder.mkdir(mode=0o700, exist_ok=True)
        target = folder / f"{job}-{step:09d}-{sha}.pt"
        created = not target.exists()  # a retried upload of a recorded step
        if created:
            os.replace(temporary, target)
        else:
            Path(temporary).unlink()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            # Re-check in this transaction: a revoke, stop or expiry during the
            # upload must not record (or unlink anything for) this worker.
            if not db.execute(
                "SELECT 1 FROM jobs WHERE id=? AND state='leased' AND worker=? AND lease=? AND deadline>?",
                (job, worker, lease, time.time()),
            ).fetchone():
                if created:
                    target.unlink()
                raise PermissionError("Assignment expired or cancelled")
            old = db.execute("SELECT step,file FROM job_progress WHERE job=?", (job,)).fetchone()
            if old and old[0] >= step:
                if created and old[1] != target.name:
                    target.unlink()
                return {"kept_step": old[0]}
            db.execute(
                "INSERT INTO job_progress VALUES (?,?,?,?,?,?) ON CONFLICT(job) DO UPDATE SET step=excluded.step, sha=excluded.sha, file=excluded.file, worker=excluded.worker, updated=excluded.updated",
                (job, step, sha, target.name, worker, time.time()),
            )
            db.execute("INSERT OR IGNORE INTO job_contributors VALUES (?,?)", (job, worker))
        if old and old[1] != target.name:
            (folder / old[1]).unlink(missing_ok=True)
        return {"kept_step": step}

    def release(self, job, worker, lease):
        """A streaming worker hands its job back (host trouble, stick pulled
        out cleanly, Ctrl+C); the uploaded progress stays for the next worker.
        Counted per worker: one bad host cannot fail a job for everyone."""
        now = time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            cursor = db.execute(
                "UPDATE jobs SET state='queued',lease=NULL,deadline=0 WHERE id=? AND state='leased' AND worker=? AND lease=? AND deadline>?",
                (job, worker, lease, now),
            )
            if cursor.rowcount != 1:
                raise PermissionError("Assignment expired or cancelled")
            row = db.execute(
                "SELECT releases FROM worker_releases WHERE job=? AND worker=?", (job, worker)
            ).fetchone()
            count = (row[0] if row else 0) + 1
            db.execute(
                "INSERT INTO worker_releases VALUES (?,?,?,?) ON CONFLICT(job, worker) DO UPDATE SET releases=excluded.releases, last=excluded.last",
                (job, worker, count, now),
            )
        return {"status": "queued", "releases": count}

    def purge(self, job):
        """Drop a finished job's streamed files once the owner has copied them."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state,result FROM jobs WHERE id=?", (job,)).fetchone()
            if not row or row[0] not in ("completed", "cancelled", "failed"):
                raise ValueError("Only finished jobs can be purged")
            progress = db.execute("SELECT file FROM job_progress WHERE job=?", (job,)).fetchone()
            db.execute("DELETE FROM job_progress WHERE job=?", (job,))
            db.execute("DELETE FROM job_metrics WHERE job=?", (job,))
            db.execute("DELETE FROM job_contributors WHERE job=?", (job,))
            db.execute("UPDATE jobs SET result=NULL WHERE id=?", (job,))
        if progress:
            (self.root / "results" / "partial" / progress[0]).unlink(missing_ok=True)
        if row[1]:
            (self.root / "results" / row[1]).unlink(missing_ok=True)

    def partial(self, job):
        with self.connect() as db:
            row = db.execute("SELECT step,sha,file FROM job_progress WHERE job=?", (job,)).fetchone()
        if not row:
            return None
        return {"step": row[0], "sha256": row[1],
                "path": self.root / "results" / "partial" / row[2]}

    def record_metrics(self, job, worker, lease, text):
        """Merge metric lines by step, so takeovers keep one complete curve."""
        spec = self.assigned(job, worker, lease)
        lines = {}
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT lines FROM job_metrics WHERE job=?", (job,)).fetchone()
            for line in ((row[0] if row else "") + "\n" + text).splitlines():
                if line.strip():
                    record = json.loads(line)
                    if (
                        not isinstance(record, dict)
                        or type(record.get("step")) is not int
                        or not 1 <= record["step"] <= spec["steps"]
                        or any(
                            type(record.get(k)) not in (int, float)
                            or not math.isfinite(record[k])
                            for k in ("train_nll", "gradient_norm")
                        )
                    ):
                        raise ValueError("Invalid metric line")
                    lines[record["step"]] = json.dumps(record, sort_keys=True)
            merged = "\n".join(lines[k] for k in sorted(lines))
            if len(merged) > MAX_METRICS:
                raise ValueError("Metrics exceed the bounded size")
            db.execute(
                "INSERT INTO job_metrics VALUES (?,?,?) ON CONFLICT(job) DO UPDATE SET lines=excluded.lines, updated=excluded.updated",
                (job, merged, time.time()),
            )
        return {"steps": len(lines)}

    def metrics(self, job):
        with self.connect() as db:
            row = db.execute("SELECT lines FROM job_metrics WHERE job=?", (job,)).fetchone()
        return [json.loads(x) for x in row[0].splitlines()] if row else []

    def overview(self, seconds=90):
        """Hosts seen recently and the state of every job (for the portal)."""
        now = time.time()
        with self.connect() as db:
            hosts = [
                {"worker": w, "info": json.loads(i), "seen_seconds_ago": round(now - s, 1),
                 "online": now - s <= seconds}
                for w, i, s in db.execute("SELECT worker,info,seen FROM worker_hosts ORDER BY worker")
            ]
            jobs = [
                {"job": j, "state": st, "worker": w, "steps": json.loads(sp)["steps"],
                 "progress_step": ps}
                for j, st, w, sp, ps in db.execute(
                    "SELECT id,state,worker,spec,(SELECT step FROM job_progress WHERE job=jobs.id) FROM jobs ORDER BY rowid DESC LIMIT 50"
                )
            ]
        return {"hosts": hosts, "jobs": jobs}

    def quarantine_unbooked(self, path, job, worker, sha):
        folder = self.root / "results" / "unbooked"
        folder.mkdir(mode=0o700, exist_ok=True)
        target = folder / f"{job}-{sha}-{time.time_ns()}.pt"
        os.replace(path, target)
        write_private(
            target.with_suffix(".json"),
            {"job": job, "worker": worker, "sha256": sha, "at": time.time(),
             "reason": "result arrived after pause/stop/expiry; not booked"},
        )
        return target

    def complete(self, job, worker, lease, result):
        with self.connect() as db:
            cursor = db.execute(
                "UPDATE jobs SET state='completed',result=? WHERE id=? AND state='leased' AND worker=? AND lease=? AND deadline>? AND NOT EXISTS (SELECT 1 FROM job_controls WHERE job=jobs.id AND desired IN ('pause','stop'))",
                (result, job, worker, lease, time.time()),
            )
            if cursor.rowcount != 1:
                raise PermissionError("Assignment expired or cancelled")
            db.execute("INSERT OR IGNORE INTO job_contributors VALUES (?,?)", (job, worker))


# Modules that decide what a training job computes. A worker whose copy
# differs (e.g. a stick built from an older UGIN) gets no jobs from a
# coordinator that requires the same trainer.
TRAINER_MODULES = ("modeltrain", "modelcore", "graphmodel", "modelconfig", "modeltypes",
                   "modeldata", "trainsettings", "lineage", "modelbundle", "modelnet",
                   "traincontrol")


def trainer_fingerprint():
    """Digest of the trainer code on disk now (local runs also use what is on disk)."""
    digest = hashlib.sha256()
    for name in TRAINER_MODULES:
        digest.update(name.encode() + b"\0" + (Path(__file__).parent / f"{name}.py").read_bytes())
    return digest.hexdigest()


class UploadBusy(Exception):
    """Another upload for the same job is still streaming."""


DISK_RESERVE = 1024**3


def make_server(queue, host, port, cert=None, key=None, max_result=MAX_RESULT,
                validate_progress=None, upload_limit=None, trainer=None,
                max_per_client=None):
    """``validate_progress(path, spec, step)`` checks every streamed or final
    checkpoint; ``upload_limit(spec)`` bounds an upload by the job's model;
    with ``trainer()`` (a fingerprint, read per claim) only workers running
    exactly that trainer code claim; ``max_per_client`` caps connections per
    address (the stick gateway; v020 workers may share one address)."""
    if host not in ("127.0.0.1", "localhost", "::1") and not (cert and key):
        raise ValueError(
            "Non-loopback binding requires TLS certificate and private key"
        )
    if bool(cert) != bool(key) or max_result <= 0:
        raise ValueError("Invalid TLS/upload configuration")
    uploading, upload_lock = set(), threading.Lock()
    validating = threading.Semaphore(1)  # one checkpoint load at a time

    def validate(path, spec, step):
        if validate_progress is not None:
            with validating:
                validate_progress(path, spec, step)

    class Handler(GuardedHandler, BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # Never log credentials or bearer lease tokens.

        def setup(self):
            self.request.settimeout(10)  # silent clients lose their slot quickly
            if isinstance(self.request, ssl.SSLSocket):
                timer = deadline(self.request, 10)  # also against trickling
                try:
                    self.request.do_handshake()
                finally:
                    timer.cancel()
            self.request.settimeout(30)
            super().setup()

        def receive(self, job, spec, what):
            """Stream one bounded upload (one per job at a time) to a temp file."""
            size = int(self.headers.get("Content-Length", "0"))
            sha = self.headers.get("X-SHA256", "")
            limit = max_result if upload_limit is None else min(max_result, upload_limit(spec))
            if not 0 < size <= limit or not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise ValueError(f"Invalid {what} size/digest")
            if shutil.disk_usage(queue.root).free < size + DISK_RESERVE:
                raise ValueError("Not enough free disk space on the coordinator")
            with upload_lock:
                if job in uploading:
                    raise UploadBusy()
                uploading.add(job)
            fd, temporary = tempfile.mkstemp(dir=queue.root / "results")
            try:
                digest = hashlib.sha256()
                with os.fdopen(fd, "wb") as target:
                    remaining = size
                    while remaining:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise ValueError(f"Truncated {what}")
                        digest.update(chunk)
                        target.write(chunk)
                        remaining -= len(chunk)
                if digest.hexdigest() != sha:
                    raise ValueError(f"{what} checksum mismatch")
            except BaseException:
                Path(temporary).unlink(missing_ok=True)
                raise
            finally:
                with upload_lock:
                    uploading.discard(job)
            return temporary, sha

        def respond(self, value, status=200):
            payload = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self.handle_request("GET")

        def do_POST(self):
            self.handle_request("POST")

        def handle_request(self, method):
            temporary = None
            try:
                worker = self.headers.get("X-Worker", "")
                token = self.headers.get("Authorization", "").removeprefix("Bearer ")
                if not queue.authenticate(worker, token):
                    self.respond({"error": "unauthorized"}, 401)
                    return
                if self.path == "/claim" and method == "POST":
                    if trainer is not None and self.headers.get("X-Trainer") != trainer():
                        self.respond({"error": "worker trainer differs; rebuild it"}, 426)
                        return
                    self.respond(queue.claim(worker))
                    return
                if self.path == "/hello" and method == "POST":
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= MAX_HELLO:
                        raise ValueError("Invalid hello size")
                    self.respond(queue.hello(worker, json.loads(self.rfile.read(size))))
                    return
                match = re.fullmatch(
                    r"/jobs/([0-9a-f]{32})/(data|initializer|renew|result|fail|release|progress|metrics|resume)",
                    self.path,
                )
                if not match:
                    self.respond({"error": "unknown route"}, 404)
                    return
                job, operation = match.groups()
                lease = self.headers.get("X-Lease", "")
                if operation == "renew" and method == "POST":
                    self.respond(queue.renew(job, worker, lease))
                    return
                if operation == "release" and method == "POST":
                    self.respond(queue.release(job, worker, lease))
                    return
                spec = queue.assigned(job, worker, lease)
                if operation == "fail" and method == "POST":
                    with queue.connect() as db:
                        changed = db.execute(
                            "UPDATE jobs SET state='failed' WHERE id=? AND state='leased' AND worker=? AND lease=? AND deadline>?",
                            (job, worker, lease, time.time()),
                        )
                        if changed.rowcount != 1:
                            raise PermissionError("Assignment expired")
                    self.respond({"status": "failed"})
                elif operation in ("data", "initializer") and method == "GET":
                    if operation == "data":
                        path = queue.root / "datasets" / f"{spec['data_sha256']}.sqlite"
                    elif spec.get("initialize_sha256"):
                        path = (
                            queue.root
                            / "initializers"
                            / (spec["initialize_sha256"] + ".npz")
                        )
                    else:
                        raise ValueError("No initializer assigned")
                    self.send_response(200)
                    self.send_header("Content-Length", str(path.stat().st_size))
                    self.end_headers()
                    with path.open("rb") as source:
                        shutil.copyfileobj(source, self.wfile, 1024 * 1024)
                elif operation == "resume" and method == "GET":
                    partial = queue.partial(job)
                    if not partial:
                        raise ValueError("No resume checkpoint")
                    path = partial["path"]
                    self.send_response(200)
                    self.send_header("Content-Length", str(path.stat().st_size))
                    self.send_header("X-SHA256", partial["sha256"])
                    self.end_headers()
                    with path.open("rb") as source:
                        shutil.copyfileobj(source, self.wfile, 1024 * 1024)
                elif operation == "metrics" and method == "POST":
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= MAX_METRICS:
                        raise ValueError("Invalid metrics size")
                    text = self.rfile.read(size).decode()
                    self.respond(queue.record_metrics(job, worker, lease, text))
                elif operation == "progress" and method == "POST":
                    step = int(self.headers.get("X-Step", "0"))
                    temporary, sha = self.receive(job, spec, "progress")
                    validate(temporary, spec, step)
                    result = queue.record_progress(job, worker, lease, step, sha, temporary)
                    temporary = None
                    self.respond(result)
                elif operation == "result" and method == "POST":
                    temporary, sha = self.receive(job, spec, "result")
                    if not queue.authenticate(worker, token):
                        raise PermissionError("Worker revoked during upload")
                    validate(temporary, spec, spec["steps"])
                    queue.assigned(job, worker, lease)
                    destination = queue.root / "results" / f"{job}-{sha}.pt"
                    os.replace(temporary, destination)
                    temporary = None
                    try:
                        queue.complete(job, worker, lease, destination.name)
                    except PermissionError:
                        # Paused/stopped/expired between upload and booking:
                        # keep the bytes for inspection under an unbookable
                        # name, bound to job, worker and digest.
                        queue.quarantine_unbooked(destination, job, worker, sha)
                        raise
                    self.respond(
                        {
                            "stored": destination.name,
                            "status": "quarantined_not_promoted",
                        }
                    )
                else:
                    self.respond({"error": "method not allowed"}, 405)
            except UploadBusy:
                self.respond({"error": "upload already running"}, 429)
            except PermissionError:
                self.respond({"error": "assignment denied"}, 403)
            except sqlite3.OperationalError:  # e.g. locked: worth a retry
                self.respond({"error": "busy"}, 503)
            except (ValueError, OSError, sqlite3.Error):
                self.respond({"error": "request rejected"}, 400)
            finally:
                if temporary:
                    Path(temporary).unlink(missing_ok=True)

    per_client = max_per_client or 32  # the class body cannot read the parameter
    tunnel = max_per_client is not None  # the stick gateway may sit behind a tunnel

    class BoundedServer(GuardedServer, ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        max_per_client = per_client
        exempt_loopback = tunnel

    server = BoundedServer((host, port), Handler)
    server.daemon_threads = True
    if cert:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(cert, key)
        server.socket = context.wrap_socket(
            server.socket, server_side=True, do_handshake_on_connect=False
        )
    return server


class Client:
    def __init__(self, url, credentials, ca=None):
        self.url = urllib.parse.urlsplit(url)
        if (
            self.url.username
            or self.url.password
            or self.url.path not in ("", "/")
            or self.url.query
            or self.url.fragment
        ):
            raise ValueError("Use a plain coordinator origin")
        if self.url.scheme != "https" and not (
            self.url.scheme == "http"
            and self.url.hostname in ("localhost", "127.0.0.1", "::1")
        ):
            raise ValueError("Remote coordinator requires HTTPS")
        self.credentials = credentials
        self.trainer = trainer_fingerprint()  # this worker's code does not change while it runs
        self.context = ssl.create_default_context(cafile=ca)

    def request(self, route, method="POST", lease=None, upload=None, download=None,
                body=None, headers=None):
        conn = (
            http.client.HTTPSConnection(
                self.url.hostname, self.url.port, timeout=30, context=self.context
            )
            if self.url.scheme == "https"
            else http.client.HTTPConnection(
                self.url.hostname, self.url.port, timeout=30
            )
        )
        extra, headers = headers, {
            "X-Worker": self.credentials["worker"],
            "Authorization": "Bearer " + self.credentials["token"],
            "X-Trainer": self.trainer,
        }
        if lease:
            headers["X-Lease"] = lease
        headers.update(extra or {})
        source = None
        try:
            if upload:
                source = open(upload, "rb")
                headers.update(
                    {
                        "Content-Length": str(Path(upload).stat().st_size),
                        "X-SHA256": file_digest(upload),
                    }
                )
            if body is not None:
                source = None
                headers["Content-Length"] = str(len(body))
            conn.request(method, route, body=source if body is None else body,
                         headers=headers)
            response = conn.getresponse()
            if response.status in (429, 503):  # transient: retry later
                raise ConnectionError(f"Coordinator busy: {response.status}")
            if response.status == 426:
                raise PermissionError(
                    "This worker's UGIN trainer differs from the coordinator's; rebuild it")
            if response.status != 200:
                raise PermissionError(
                    f"Coordinator rejected request: {response.status}"
                )
            if download:
                with open(download, "xb") as target:
                    shutil.copyfileobj(response, target, 1024 * 1024)
                    received = target.tell()
                expected = response.getheader("Content-Length")
                if expected is not None and received != int(expected):
                    # A connection that closed early is a transfer fault,
                    # not a bad job.
                    Path(download).unlink(missing_ok=True)
                    raise ConnectionError("Truncated download")
                return None
            payload = response.read(1024 * 1024 + 1)
            if len(payload) > 1024 * 1024:
                raise ValueError("Oversized coordinator message")
            return json.loads(payload)
        finally:
            if source:
                source.close()
            conn.close()


class Streamer(threading.Thread):
    """Uploads each new checkpoint and the metric curve while training runs."""

    def __init__(self, client, route, lease, run, stopped, interval=2.0):
        super().__init__(daemon=True)
        self.client, self.route, self.lease = client, route, lease
        self.run_dir, self.stopped, self.interval = run, stopped, interval
        self.sent_step, self.sent_lines, self.lock = 0, 0, threading.Lock()
        self.covered = 0  # highest step whose metric line was sent
        self.uploads = 0

    def flush(self):
        with self.lock:
            metrics = self.run_dir / "metrics.jsonl"
            if metrics.exists():
                lines = metrics.read_text().splitlines()
                complete = [x for x in lines if x.endswith("}")]
                if len(complete) > self.sent_lines:
                    body = "\n".join(complete[self.sent_lines:]).encode()
                    try:
                        self.client.request(self.route + "/metrics", lease=self.lease,
                                            body=body)
                        for text in complete[self.sent_lines:]:
                            with contextlib.suppress(ValueError, KeyError, TypeError):
                                self.covered = max(self.covered, int(json.loads(text)["step"]))
                    except PermissionError:
                        # Rejected lines (e.g. non-finite loss) stay rejected,
                        # and no checkpoint past them is uploaded: no curve gap.
                        pass
                    self.sent_lines = len(complete)
            # Only a checkpoint whose metric lines were already sent is
            # uploaded, so a takeover always continues a gap-free curve (the
            # trainer may write an evaluation checkpoint before its line).
            final = None
            for path in sorted(self.run_dir.glob("step-*.pt")):
                step = int(path.stem.split("-")[1])
                if self.sent_step < step <= self.covered:
                    final = (step, path)
            if final:
                step, path = final
                try:
                    self.client.request(self.route + "/progress", lease=self.lease,
                                        upload=path, headers={"X-Step": str(step)})
                    self.uploads += 1
                    # Uploaded: older local checkpoints are no longer needed.
                    for old in self.run_dir.glob("step-*.pt"):
                        if int(old.stem.split("-")[1]) < step:
                            old.unlink(missing_ok=True)
                except PermissionError:
                    pass  # the final step is the result itself, not progress
                self.sent_step = step

    def run(self):
        while not self.stopped.wait(self.interval):
            try:
                self.flush()
            except Exception:
                pass  # transient network trouble; the next round retries


def work_once(
    home,
    client,
    device="cpu",
    max_steps=10000,
    max_parameters=1000000000,
    max_context=8192,
    max_seconds=3600,
    stream_seconds=None,
):
    """Claim and run one job. With ``stream_seconds`` the trainer checkpoints
    that often and every new checkpoint plus the metric curve is uploaded at
    once, so a worker that vanishes (e.g. a pulled USB stick) loses at most
    that interval; the next worker resumes exactly from the last upload."""
    if (
        isinstance(max_seconds, bool)
        or not isinstance(max_seconds, (int, float))
        or not math.isfinite(max_seconds)
        or not 0 < max_seconds <= 86400
    ):
        raise ValueError("Worker time budget must be finite and at most 86400 seconds")
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device):
        raise ValueError("Worker requires an explicit CPU or CUDA device")
    from .modeltypes import configuration

    spec = client.request("/claim")
    if spec is None:
        return {"status": "idle"}
    from .trainsettings import validate

    settings = (
        validate(spec["training_settings"]) if "training_settings" in spec else None
    )
    cfg = configuration(spec["config"])
    cfg.validate()
    if not re.fullmatch(r"[0-9a-f]{32}", spec["id"]) or not re.fullmatch(
        r"[0-9a-f]{64}", spec["data_sha256"]
    ):
        raise ValueError("Invalid assignment")
    if (
        not 0 < spec["steps"] <= max_steps
        or cfg.parameters() > max_parameters
        or cfg.context > max_context
    ):
        raise ValueError("Job exceeds worker owner limits")
    if not 0 < spec["batch"] <= 64 or not 0 < spec["accumulate"] <= 1024:
        raise ValueError("Job batch exceeds worker limits")
    root = initialize(home) / "workers" / f"{spec['id']}-{secrets.token_hex(4)}"
    root.mkdir()
    lease = spec["lease"]
    route = f"/jobs/{spec['id']}"
    stopped, failed = threading.Event(), threading.Event()
    control = {"desired": "run"}
    renewal_lock = threading.Lock()

    def refresh_control():
        with renewal_lock:
            response = client.request(route + "/renew", lease=lease)
            desired = response.get("desired", "run")
            if desired not in ("run", "pause", "stop"):
                raise ValueError("Invalid authenticated worker control")
            control["desired"] = desired
            return desired

    # A streaming worker rides out short network blips; a refusal ends it.
    tolerance = RENEW_TOLERANCE if stream_seconds else 0

    def heartbeat():
        last_ok = time.monotonic()
        while not stopped.is_set():
            try:
                refresh_control()
                last_ok = time.monotonic()
            except PermissionError:
                failed.set()
                return
            except Exception:
                if time.monotonic() - last_ok >= tolerance:
                    failed.set()
                    return
            if stopped.wait(2):
                return

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    deadline = time.monotonic() + max_seconds
    streamer = None
    try:
        dataset = root / "data.sqlite"
        client.request(route + "/data", method="GET", lease=lease, download=dataset)
        if file_digest(dataset) != spec["data_sha256"]:
            raise ValueError("Downloaded dataset checksum mismatch")
        (root / "config.json").write_text(json.dumps(spec["config"]))
        command = [
            sys.executable,
            "-m",
            "ugin.modeltrain",
            "train",
            "--config",
            str(root / "config.json"),
            "--data",
            str(dataset),
            "--output",
            str(root / "run"),
            "--steps",
            str(spec["steps"]),
            "--batch",
            str(spec["batch"]),
            "--accumulate",
            str(spec["accumulate"]),
            "--device",
            device,
        ]
        if settings is not None:
            for key, value in settings.items():
                if value is not None:
                    command += ["--" + key.replace("_", "-"), str(value)]
        resume = spec.get("resume")
        if resume:
            if (
                not isinstance(resume, dict)
                or type(resume.get("step")) is not int
                or not 0 < resume["step"] < spec["steps"]
                or not re.fullmatch(r"[0-9a-f]{64}", str(resume.get("sha256")))
            ):
                raise ValueError("Invalid resume point")
            restart = root / "resume.pt"
            client.request(route + "/resume", method="GET", lease=lease, download=restart)
            if file_digest(restart) != resume["sha256"]:
                raise ValueError("Resume checkpoint digest mismatch")
            # The checkpoint carries weights, optimizer, RNG and settings; the
            # trainer verifies data, settings and architecture on resume.
            command += ["--resume", str(restart)]
        elif spec.get("initialize_sha256"):
            from .modelbundle import inspect_bundle

            sha = spec["initialize_sha256"]
            if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise ValueError("Invalid initializer fingerprint")
            initial = root / "initialize.npz"
            client.request(
                route + "/initializer", method="GET", lease=lease, download=initial
            )
            if file_digest(initial) != sha:
                raise ValueError("Initializer digest mismatch")
            metadata, _ = inspect_bundle(initial, max_parameters)
            if metadata["config"] != spec["config"]:
                raise ValueError("Initializer architecture mismatch")
            command += ["--initialize-bundle", str(initial)]
        from .workerresources import run as run_bounded_worker

        if stream_seconds:
            command += ["--checkpoint-seconds", str(stream_seconds)]
            streamer = Streamer(client, route, lease, root / "run", stopped)
            streamer.start()
        from .resourceguard import estimate_training_bytes

        run_bounded_worker(
            command, root, deadline, failed, device, desired=lambda: control["desired"],
            need_bytes=estimate_training_bytes(cfg, spec["batch"], device),
            # A soft stop only pays off when the progress was streamed.
            soft_key=spec["id"] if stream_seconds else None,
        )
        if streamer:
            streamer.flush()
        if failed.is_set():
            raise PermissionError("Lease lost")
        while refresh_control() == "pause":
            if failed.wait(0.1):
                raise PermissionError("Lease lost")
            if time.monotonic() >= deadline:
                raise TimeoutError("Worker time budget exhausted while paused")
            stopped.wait(1)
        if control["desired"] == "stop":
            return {"status": "cancelled", "result_uploaded": False}
        result = root / "run" / f"step-{spec['steps']:09d}.pt"
        return client.request(route + "/result", lease=lease, upload=result)
    except BaseException as exc:
        from .resourceguard import ResourceDeferred

        # A RAM limit is never the job's fault (decision 14): hand it back.
        if isinstance(exc, ResourceDeferred) or (
            stream_seconds and not isinstance(exc, ValueError)
        ):
            # Host trouble, not a bad job: the next worker continues from the
            # last upload instead of the job failing.
            operation = "/release"
            if streamer:
                with contextlib.suppress(Exception):
                    streamer.flush()
        elif isinstance(exc, Exception):
            operation = "/fail"
        else:
            raise
        try:
            client.request(route + operation, lease=lease)
        except Exception:
            pass  # Lost leases cannot change a later assignment; expiration handles it.
        raise
    finally:
        stopped.set()
        thread.join(timeout=35)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("add-worker")
    p.add_argument("--name", required=True)
    p.add_argument("--credentials", required=True)
    p = sub.add_parser("revoke-worker")
    p.add_argument("--name", required=True)
    p = sub.add_parser("submit")
    p.add_argument("--data", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--accumulate", type=int, default=1)
    p.add_argument("--initialize-bundle")
    p.add_argument(
        "--training-settings", help="JSON file with all five training settings"
    )
    sub.add_parser("status")
    p = sub.add_parser("cancel")
    p.add_argument("--job", required=True)
    p = sub.add_parser("serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--cert")
    p.add_argument("--key")
    p.add_argument("--max-result-bytes", type=int, default=MAX_RESULT)
    p = sub.add_parser("worker")
    p.add_argument("--url", required=True)
    p.add_argument("--credentials", required=True)
    p.add_argument("--ca")
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-steps", type=int, default=10000)
    p.add_argument("--max-parameters", type=int, default=1000000000)
    p.add_argument("--max-context", type=int, default=8192)
    p.add_argument("--max-seconds", type=int, default=3600)
    args = parser.parse_args()
    if args.command == "worker":
        client = Client(
            args.url, json.loads(Path(args.credentials).read_text()), args.ca
        )
        print(
            json.dumps(
                work_once(
                    args.home,
                    client,
                    args.device,
                    args.max_steps,
                    args.max_parameters,
                    args.max_context,
                    args.max_seconds,
                )
            )
        )
        return
    queue = Queue(args.home)
    if args.command == "add-worker":
        queue.add_worker(args.name, args.credentials)
        print("Worker registered; transfer its credential file privately.")
    elif args.command == "revoke-worker":
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.name):
            raise ValueError("Invalid worker name")
        (queue.root / "credentials" / f"{args.name}.json").unlink()
        with queue.connect() as db:
            db.execute(
                "UPDATE jobs SET state='queued',worker=NULL,lease=NULL,deadline=0 WHERE state='leased' AND worker=?",
                (args.name,),
            )
    elif args.command == "submit":
        print(
            queue.submit(
                args.data,
                json.loads(Path(args.config).read_text()),
                args.steps,
                args.batch,
                args.accumulate,
                args.initialize_bundle,
                training_settings=json.loads(Path(args.training_settings).read_text())
                if args.training_settings
                else None,
            )
        )
    elif args.command == "status":
        with queue.connect() as db:
            print(
                json.dumps(
                    db.execute(
                        "SELECT id,state,worker,deadline,result FROM jobs"
                    ).fetchall(),
                    indent=2,
                )
            )
    elif args.command == "cancel":
        print(json.dumps(queue.control(args.job, "stop")))
    else:
        server = make_server(
            queue, args.host, args.port, args.cert, args.key, args.max_result_bytes
        )
        try:
            server.serve_forever()
        finally:
            server.server_close()


if __name__ == "__main__":
    main()

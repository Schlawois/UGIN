"""Private, bounded USD staging. Uploading bytes grants no dispatch permission.

All paths are fixed descendants of the USD state directory. Production requires
USD-owned private files beneath a trusted root-owned ancestor chain. The brain
never supplies a filesystem path, and existing IPC/rate limits remain intact.
"""

import base64
import binascii
import contextlib
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import stat
import time
from pathlib import Path

from .common import Denied, atomic_write, canonical
from .trainsettings import checkpoint_settings

CHUNK_BYTES = 32768
MAX_JOB_BYTES = 32 * 1024**2
MAX_ACTIVE = 4
MAX_JOBS = 16
MAX_RESERVED_BYTES = 128 * 1024**2
# Interrupted begin operations are kept for inspection, never deleted.
MAX_QUARANTINED = 64
STAGE_OPERATIONS = {
    "training.stage." + name
    for name in ("begin", "chunk", "finalize", "status", "abort")
}
RESULT_OPERATIONS = {"training.result.info", "training.result.chunk"}
MAX_RESULT_BYTES = 2 * 1024**3


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value):
        raise Denied("Invalid private staging identifier")
    return value


def sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise Denied("SHA256 required")
    return value


def manifest(value):
    fields = {
        "worker",
        "config",
        "steps",
        "batch",
        "accumulate",
        "data_sha256",
        "data_bytes",
        "initialize_sha256",
        "initialize_bytes",
    }
    if not isinstance(value, dict) or set(value) not in (
        fields,
        fields | {"training_settings"},
    ):
        raise Denied("Exact dispatch manifest required")
    if len(canonical(value)) > 10000 or not isinstance(value["config"], dict):
        raise Denied("Bounded model configuration required")
    if not isinstance(value["worker"], str) or not re.fullmatch(
        r"[A-Za-z0-9_-]{1,64}", value["worker"]
    ):
        raise Denied("Invalid worker")
    if type(value["steps"]) is not int or not 1 <= value["steps"] <= 100000:
        raise Denied("Invalid training budget")
    try:
        checkpoint_settings(
            value.get("training_settings"), value["batch"], value["accumulate"]
        )
    except (TypeError, ValueError) as exc:
        raise Denied("Invalid training settings") from exc
    files = {"data.sqlite": (value["data_bytes"], sha(value["data_sha256"]))}
    if value["initialize_sha256"] is not None:
        files["initialize.npz"] = (
            value["initialize_bytes"],
            sha(value["initialize_sha256"]),
        )
    elif type(value["initialize_bytes"]) is not int or value["initialize_bytes"] != 0:
        raise Denied("Unexpected initializer bytes")
    if (
        any(
            type(size) is not int or not 0 < size <= MAX_JOB_BYTES
            for size, _ in files.values()
        )
        or sum(size for size, _ in files.values()) > MAX_JOB_BYTES
    ):
        raise Denied("Private staging is limited to 32 MiB per job")
    return files


class Staging:
    def __init__(self, root, production=False, admin_uid=0):
        self.root = Path(root).absolute()
        self.base = self.root / "usd" / "dispatch-staging"
        self.production = production
        self.admin_uid = admin_uid

    def trusted(self, path, private=False):
        path = Path(path).absolute()
        if not path.is_relative_to(self.root):
            raise Denied("Staging escaped USD state")
        for item in (path, *path.parents):
            info = item.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise Denied("Symlink in private USD staging")
            inside = item.is_relative_to(self.root)
            if inside and (info.st_uid != os.getuid() or info.st_mode & 0o022):
                raise Denied("USD-owned non-writable staging boundary required")
            if (
                self.production
                and not inside
                and (info.st_uid != 0 or info.st_mode & 0o022)
            ):
                raise Denied("Root-controlled staging ancestors required")
        info = path.lstat()
        if private and info.st_mode & 0o077:
            raise Denied("Private USD staging permissions required")
        if stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
            raise Denied("Hardlinked staging file refused")
        return info

    def exists(self, job):
        return (self.base / identifier(job)).exists() or (self.base / job).is_symlink()

    @contextlib.contextmanager
    def locked(self):
        self.trusted(self.root / "usd")
        if not self.base.exists():
            self.base.mkdir(mode=0o700)
        self.trusted(self.base, private=True)
        path = self.base / ".lock"
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            self.trusted(path, private=True)
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.cleanup_retired()
            self.quarantine_incomplete()
            yield
        finally:
            os.close(fd)

    def cleanup_retired(self):
        # Only this service creates these markers, after a durable queue copy and
        # receipt have been verified. Fixed-name unlinking is safe after a crash;
        # never recurse through a supplied directory or follow a symlink.
        for folder in self.base.glob(".retired-*"):
            if not re.fullmatch(r"\.retired-[0-9a-f]{32}", folder.name):
                raise Denied("Unknown private retirement marker")
            if not stat.S_ISDIR(self.trusted(folder, private=True).st_mode):
                raise Denied("Invalid private retirement directory")
            paths = list(folder.iterdir())
            if any(
                path.name
                not in {"manifest.json", "state.json", "data.sqlite", "initialize.npz"}
                for path in paths
            ):
                raise Denied("Unexpected private retirement content")
            for path in paths:
                if not stat.S_ISREG(self.trusted(path, private=True).st_mode):
                    raise Denied("Invalid private retirement payload")
            for path in paths:
                path.unlink()
            folder.rmdir()

    @property
    def quarantine(self):
        return self.root / "usd" / "dispatch-staging-quarantine"

    def quarantined(self, job):
        if not self.quarantine.exists():
            return False
        return any(self.quarantine.glob(identifier(job) + "-*"))

    def quarantine_incomplete(self):
        """Move interrupted ``begin`` leftovers out of the quota-relevant base.

        Only two shapes qualify: ``.preparing-<job>`` (current atomic begin) and
        a legacy ``<job>`` directory without state.json. Both can hold only the
        manifest and still-empty declared payload files, because chunks require
        a committed state. Anything else is refused for administrative review.
        """
        candidates = []
        for folder in self.base.iterdir():
            match = re.fullmatch(r"(?:\.preparing-)?([0-9a-f]{32})", folder.name)
            if match and (
                folder.name.startswith(".") or not (folder / "state.json").exists()
            ):
                candidates.append((folder, match.group(1)))
        for folder, job in candidates:
            if not stat.S_ISDIR(self.trusted(folder, private=True).st_mode):
                raise Denied("Invalid incomplete staging entry")
            paths = list(folder.iterdir())
            names = {path.name for path in paths}
            declared = set()
            if "manifest.json" in names:
                try:
                    declared = set(manifest(self.read(folder / "manifest.json")))
                except (Denied, ValueError, KeyError, TypeError):
                    raise Denied(
                        "Incomplete staging manifest requires inspection"
                    ) from None
            # atomic_write temporaries (".ugin-XXXXXXXX") survive a hard kill.
            temporaries = {n for n in names if re.fullmatch(r"\.ugin-\w{8}", n)}
            if not names - temporaries <= {"manifest.json", "state.json", *declared}:
                raise Denied("Unexpected incomplete staging content")
            for path in paths:
                info = self.trusted(path, private=True)
                if not stat.S_ISREG(info.st_mode):
                    raise Denied("Invalid incomplete staging payload")
                if path.name in declared and info.st_size != 0:
                    raise Denied("Incomplete staging unexpectedly holds payload")
            if not self.quarantine.exists():
                self.quarantine.mkdir(mode=0o700)
            self.trusted(self.quarantine, private=True)
            if len(list(self.quarantine.iterdir())) >= MAX_QUARANTINED:
                raise Denied("Staging quarantine full; administrative review required")
            folder.rename(self.quarantine / f"{job}-{time.time_ns()}")
            for directory in (self.base, self.quarantine):
                fd = os.open(directory, os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)

    def retire(self, job, request):
        """Release duplicate staging bytes only after verified durable handoff."""
        with self.locked():
            folder, state, value, files = self.record(job)
            if state["status"] != "staged":
                raise Denied("Only finalized staging can be retired")
            receipt = self.read(
                self.root
                / "usd"
                / "dispatch-receipts"
                / (identifier(request) + ".json")
            )
            queued_job = identifier(receipt["job"])
            network = self.root / "usd" / "distributed" / "network"
            self.trusted(network / "queue.sqlite")
            with sqlite3.connect(
                (network / "queue.sqlite").as_uri() + "?mode=ro", uri=True
            ) as db:
                row = db.execute(
                    "SELECT spec FROM jobs WHERE id=?", (queued_job,)
                ).fetchone()
            if not row or not isinstance(row[0], str) or len(row[0]) > 12000:
                raise Denied("Durable approved queue entry missing")
            spec = json.loads(row[0])
            if (
                spec.get("id") != queued_job
                or spec.get("allowed_worker") != value["worker"]
                or receipt["worker"] != value["worker"]
            ):
                raise Denied("Durable queue recipient differs")
            for name in (
                "config",
                "steps",
                "batch",
                "accumulate",
                "training_settings",
                "data_sha256",
                "initialize_sha256",
            ):
                if canonical(spec.get(name)) != canonical(value.get(name)):
                    raise Denied("Durable queue differs from staged approval")
            for name, (size, fingerprint) in files.items():
                destination = (
                    network
                    / ("datasets" if name == "data.sqlite" else "initializers")
                    / (fingerprint + (".sqlite" if name == "data.sqlite" else ".npz"))
                )
                self.payload(destination, size, fingerprint)
            retired = self.base / (".retired-" + identifier(job))
            folder.rename(retired)
            fd = os.open(self.base, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            self.cleanup_retired()

    def read(self, path, maximum=12000):
        info = self.trusted(path, private=True)
        if not stat.S_ISREG(info.st_mode) or info.st_size > maximum:
            raise Denied("Invalid bounded USD staging file")
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
            data = stream.read(maximum + 1)
        if len(data) > maximum:
            raise Denied("Staging file grew")
        return json.loads(data)

    def record(self, job):
        folder = self.base / identifier(job)
        if not stat.S_ISDIR(self.trusted(folder, private=True).st_mode):
            raise Denied("Staging directory required")
        state = self.read(folder / "state.json")
        value = self.read(folder / "manifest.json")
        files = manifest(value)
        if state["manifest_sha256"] != hashlib.sha256(canonical(value)).hexdigest():
            raise Denied("Staged manifest changed")
        if (
            state["status"] not in ("uploading", "staged")
            or type(state["owner"]) is not int
        ):
            raise Denied("Invalid staging state")
        if {p.name for p in folder.iterdir()} != {
            "manifest.json",
            "state.json",
            *files,
        }:
            raise Denied("Unexpected staging files")
        return folder, state, value, files

    def payload(self, path, size, expected):
        info = self.trusted(path, private=True)
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise Denied("Staged payload size changed")
        digest = hashlib.sha256()
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
            for block in iter(lambda: stream.read(CHUNK_BYTES), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise Denied("Staged payload digest changed")

    def finalized(self, job):
        with self.locked():
            folder, state, value, files = self.record(job)
            if state["status"] != "staged":
                raise Denied("Upload is not finalized")
            for name, (size, expected) in files.items():
                self.payload(folder / name, size, expected)
                if (folder / name).stat().st_mode & 0o222:
                    raise Denied("Finalized payload must be read-only")
            return folder, value

    def handle(self, uid, op, params):
        if op not in STAGE_OPERATIONS or not isinstance(params, dict):
            raise Denied("Unknown private staging operation")
        with self.locked():
            if op == "training.stage.begin":
                if set(params) != {"job", "manifest"}:
                    raise Denied("Job and manifest required")
                job = identifier(params["job"])
                value = params["manifest"]
                files = manifest(value)
                folder = self.base / job
                if (
                    folder.exists()
                    or folder.is_symlink()
                    or (self.root / "usd" / "dispatch" / job).exists()
                ):
                    raise Denied("Staging ID already exists; inspect status")
                jobs = [p for p in self.base.iterdir() if p.name != ".lock"]
                if len(jobs) >= MAX_JOBS:
                    raise Denied(
                        "Stored staging job quota exhausted; owner cleanup required"
                    )
                reserved, active = 0, 0
                for existing in jobs:
                    _, state, _, declared = self.record(existing.name)
                    reserved += sum(size for size, _ in declared.values())
                    active += state["status"] == "uploading"
                if (
                    active >= MAX_ACTIVE
                    or reserved + sum(size for size, _ in files.values())
                    > MAX_RESERVED_BYTES
                ):
                    raise Denied("Private staging active/reserved quota exhausted")
                # Build the complete entry under an unpublished name and publish
                # it with one atomic rename; a crash leaves only .preparing-*.
                preparing = self.base / (".preparing-" + job)
                preparing.mkdir(mode=0o700)
                fingerprint = hashlib.sha256(canonical(value)).hexdigest()
                atomic_write(preparing / "manifest.json", canonical(value), mode=0o400)
                for name in files:
                    fd = os.open(
                        preparing / name,
                        os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                        0o600,
                    )
                    os.close(fd)
                state = {
                    "owner": uid,
                    "status": "uploading",
                    "manifest_sha256": fingerprint,
                }
                atomic_write(preparing / "state.json", canonical(state))
                preparing.rename(folder)
                fd = os.open(self.base, os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
                return {
                    "job": job,
                    "status": "uploading",
                    "manifest_sha256": fingerprint,
                    "chunk_bytes": CHUNK_BYTES,
                }
            expected_fields = {
                "training.stage.status": {"job"},
                "training.stage.abort": {"job"},
                "training.stage.chunk": {"job", "file", "offset", "data", "sha256"},
                "training.stage.finalize": {"job", "manifest_sha256"},
            }[op]
            if set(params) != expected_fields:
                raise Denied("Exact staging operation fields required")
            if op in {
                "training.stage.status",
                "training.stage.abort",
            } and not self.exists(params["job"]):
                if self.quarantined(params["job"]):
                    return {"job": params["job"], "status": "quarantined_incomplete"}
                return {"job": params["job"], "status": "missing"}
            folder, state, value, files = self.record(params["job"])
            if uid not in (state["owner"], self.admin_uid):
                raise Denied("Staging belongs to another requester")
            if op == "training.stage.abort":
                folder.rename(self.base / (".retired-" + identifier(params["job"])))
                self.cleanup_retired()
                return {"job": params["job"], "status": "aborted"}
            if op == "training.stage.status":
                offsets = {}
                for name, (size, _) in files.items():
                    actual = self.trusted(folder / name, private=True).st_size
                    if actual > size:
                        raise Denied("Oversized staged payload")
                    offsets[name] = actual
                return {
                    "job": params["job"],
                    "status": state["status"],
                    "manifest_sha256": state["manifest_sha256"],
                    "offsets": offsets,
                    "chunk_bytes": CHUNK_BYTES,
                }
            if state["status"] != "uploading":
                raise Denied("Finalized staging is immutable")
            if op == "training.stage.chunk":
                name, offset, data = params["file"], params["offset"], params["data"]
                if (
                    not isinstance(name, str)
                    or name not in files
                    or type(offset) is not int
                    or offset < 0
                ):
                    raise Denied("Invalid staged file or offset")
                if not isinstance(data, str) or not 0 < len(data) <= 4 * (
                    (CHUNK_BYTES + 2) // 3
                ):
                    raise Denied("Oversized or empty staging chunk")
                try:
                    chunk = base64.b64decode(data, validate=True)
                except (ValueError, binascii.Error) as exc:
                    raise Denied("Invalid base64 chunk") from exc
                if (
                    not 0 < len(chunk) <= CHUNK_BYTES
                    or base64.b64encode(chunk).decode() != data
                    or hashlib.sha256(chunk).hexdigest() != sha(params["sha256"])
                ):
                    raise Denied("Chunk encoding or digest differs")
                path = folder / name
                info = self.trusted(path, private=True)
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_size != offset
                    or offset + len(chunk) > files[name][0]
                ):
                    raise Denied("Staging offset/declared size differs")
                fd = os.open(path, os.O_WRONLY | os.O_NOFOLLOW)
                try:
                    os.lseek(fd, offset, os.SEEK_SET)
                    view = memoryview(chunk)
                    while view:
                        view = view[os.write(fd, view) :]
                    os.fsync(fd)
                finally:
                    os.close(fd)
                return {
                    "job": params["job"],
                    "file": name,
                    "next_offset": offset + len(chunk),
                }
            if sha(params["manifest_sha256"]) != state["manifest_sha256"]:
                raise Denied("Finalize manifest binding differs")
            for name, (size, expected) in files.items():
                self.payload(folder / name, size, expected)
            for name in files:
                (folder / name).chmod(0o400)
            state["status"] = "staged"
            atomic_write(folder / "state.json", canonical(state), mode=0o400)
            return {
                "job": params["job"],
                "status": "staged",
                "manifest": value,
                "manifest_sha256": state["manifest_sha256"],
                "dispatch_approved": False,
            }


class Results:
    """Return only the original requester's approved, completed job bytes."""

    def __init__(self, service):
        self.service = service
        self.checked = {}

    @staticmethod
    def signature(info):
        return (
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
        )

    def handle(self, uid, op, params):
        fields = (
            {"request"}
            if op == "training.result.info"
            else {"request", "offset", "length", "sha256"}
        )
        if (
            op not in RESULT_OPERATIONS
            or not isinstance(params, dict)
            or set(params) != fields
        ):
            raise Denied("Exact result operation fields required")
        request = identifier(params["request"])
        service = self.service
        trusted = service.private_staging
        with service.approvals.lock:
            approval = dict(service.approvals.row(request))
        if (
            uid not in (approval["owner"], service.admin_uid)
            or approval["action"] != "training.dispatch"
            or approval["status"] != "ausgeführt"
        ):
            raise Denied("An executed dispatch owned by this requester is required")
        approved = json.loads(approval["params"])["manifest"]
        receipt = trusted.read(
            service.root / "usd" / "dispatch-receipts" / (request + ".json")
        )
        job = identifier(receipt["job"])
        network = service.root / "usd" / "distributed" / "network"
        trusted.trusted(service.root / "usd", private=True)
        trusted.trusted(network / "queue.sqlite")
        with sqlite3.connect(
            (network / "queue.sqlite").absolute().as_uri() + "?mode=ro", uri=True
        ) as db:
            row = db.execute(
                "SELECT state,spec,result FROM jobs WHERE id=?", (job,)
            ).fetchone()
        if (
            not row
            or row[0] != "completed"
            or not isinstance(row[1], str)
            or len(row[1]) > 12000
        ):
            raise Denied("Approved worker result is not completed")
        spec = json.loads(row[1])
        if (
            spec.get("id") != job
            or spec.get("allowed_worker") != receipt["worker"]
            or receipt["worker"] != approved["worker"]
        ):
            raise Denied("Result recipient binding differs")
        for name in (
            "data_sha256",
            "config",
            "steps",
            "batch",
            "accumulate",
            "initialize_sha256",
            "training_settings",
        ):
            if canonical(spec.get(name)) != canonical(approved.get(name)):
                raise Denied("Result job differs from the approved manifest")
        match = re.fullmatch(re.escape(job) + r"-([0-9a-f]{64})\.pt", row[2] or "")
        if not match:
            raise Denied("Invalid result quarantine filename")
        expected = match[1]
        path = network / "results" / row[2]
        info = trusted.trusted(path, private=True)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_RESULT_BYTES:
            raise Denied("Invalid bounded result file")
        signature = self.signature(info)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            if self.signature(os.fstat(stream.fileno())) != signature:
                raise Denied("Result file changed while opening")
            key = (request, expected)
            if self.checked.get(key) != signature:
                fingerprint = hashlib.sha256()
                for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
                    fingerprint.update(chunk)
                if (
                    fingerprint.hexdigest() != expected
                    or self.signature(os.fstat(stream.fileno())) != signature
                ):
                    raise Denied("Result checksum or file identity changed")
                if len(self.checked) >= 16:
                    self.checked.clear()
                self.checked[key] = signature
            result = {
                "request": request,
                "job": job,
                "sha256": expected,
                "size": info.st_size,
                "bytes": info.st_size,
                "chunk_bytes": CHUNK_BYTES,
                "status": "quarantined",
                "result_requires_assessment": True,
            }
            if op == "training.result.info":
                return dict(result, manifest=approved, spec=spec)
            offset, length = params["offset"], params["length"]
            if (
                sha(params["sha256"]) != expected
                or type(offset) is not int
                or type(length) is not int
                or not 0 <= offset < info.st_size
                or not 1 <= length <= CHUNK_BYTES
                or offset + length > info.st_size
            ):
                raise Denied("Result chunk bounds or digest differ")
            stream.seek(offset)
            data = stream.read(length)
            if (
                len(data) != length
                or self.signature(os.fstat(stream.fileno())) != signature
            ):
                raise Denied("Result changed during read")
            return dict(
                result,
                offset=offset,
                next_offset=offset + length,
                data=base64.b64encode(data).decode(),
            )

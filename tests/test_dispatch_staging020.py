import base64
import hashlib
import importlib.util
import json
import os
import shutil
import socket as sockets
import threading
import time
import unittest
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from ugin.common import Denied, digest, rpc, serve
from ugin.dispatch_service import DispatchUSD
from ugin.dispatch_staging import CHUNK_BYTES, MAX_JOB_BYTES, MAX_RESULT_BYTES
from ugin.security import build_manifest

PROJECT = Path(__file__).resolve().parent.parent


def fingerprint(value):
    return hashlib.sha256(value).hexdigest()


def wait_until_accepting(path, timeout=3):
    # serve() calls bind() (the socket file appears), then chmod() and only
    # then listen(); a connect() in between is refused. The file existing is
    # therefore no readiness signal: wait for a real connect to succeed. The
    # probe closes without sending, which serve() rejects and keeps serving.
    deadline = time.monotonic() + timeout
    while True:
        with sockets.socket(sockets.AF_UNIX) as probe:
            probe.settimeout(1)
            try:
                probe.connect(str(path))
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() >= deadline:
                    return False
            else:
                return True
        time.sleep(0.01)


class PrivateDispatchStagingTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = self.root / "config"
        shutil.copytree(PROJECT / "config", self.config)
        build_manifest(
            self.config, [self.config / "core.json", self.config / "policy.json"]
        )
        self.usd = DispatchUSD(
            self.root / "service", self.config, 10001, 0, "unused", owner_uid=20002
        )
        self.healthy = patch.object(
            self.usd, "healthy", return_value={"integrity": True, "os_boundary": False}
        )
        self.healthy.start()
        self.data = b"exact staged data" * 2200
        self.value = {
            "worker": "worker",
            "config": {
                "width": 8,
                "layers": 1,
                "heads": 2,
                "context": 256,
                "expansion": 2,
                "checkpoint_blocks": False,
            },
            "steps": 1,
            "batch": 2,
            "accumulate": 1,
            "data_sha256": fingerprint(self.data),
            "data_bytes": len(self.data),
            "initialize_sha256": None,
            "initialize_bytes": 0,
        }

    def tearDown(self):
        self.healthy.stop()
        self.usd.approvals.db.close()
        self.temp.cleanup()

    def call(self, op, params=None, uid=None, identifier=None):
        return self.usd.handle(
            self.usd.brain_uid if uid is None else uid,
            {
                "v": 1,
                "id": identifier or uuid.uuid4().hex,
                "op": op,
                "params": params or {},
            },
        )

    def begin(self, value=None):
        job = uuid.uuid4().hex
        response = self.call(
            "training.stage.begin", {"job": job, "manifest": value or self.value}
        )
        return job, response["manifest_sha256"]

    def chunk(self, job, offset, value, filename="data.sqlite", **extra):
        return self.call(
            "training.stage.chunk",
            {
                "job": job,
                "file": filename,
                "offset": offset,
                "data": base64.b64encode(value).decode(),
                "sha256": fingerprint(value),
                **extra,
            },
        )

    def upload(self, data=None, value=None):
        data = self.data if data is None else data
        value = self.value if value is None else value
        job, manifest_sha = self.begin(value)
        for offset in range(0, len(data), CHUNK_BYTES):
            self.chunk(job, offset, data[offset : offset + CHUNK_BYTES])
        response = self.call(
            "training.stage.finalize", {"job": job, "manifest_sha256": manifest_sha}
        )
        return job, response

    def approve(self, request):
        session = self.call("admin.open", uid=0)["session"]
        pending = self.call("admin.pending", {"session": session}, uid=0)
        row = next(item for item in pending if item["id"] == request)
        code = self.call(
            "admin.challenge", {"session": session, "request": request}, uid=0
        )["code"]
        return self.call(
            "admin.confirm",
            {
                "session": session,
                "request": request,
                "code": code,
                "digest": row["digest"],
            },
            uid=0,
        )

    def queued_fixture(self, expect_retired=True):
        from ugin.modeldata import prepare
        from ugin.modelnet import Queue

        source = self.root / (uuid.uuid4().hex + ".jsonl")
        source.write_text(
            "".join(
                json.dumps(
                    {
                        "domain": "Fixture",
                        "question": f"Question {n}",
                        "answer": str(n),
                        "family": f"fixture-{n}",
                        "provenance": "Manual transfer regression fixture",
                        "license": "Test",
                    }
                )
                + "\n"
                for n in range(30)
            )
        )
        dataset = source.with_suffix(".sqlite")
        prepare(source, dataset, 256)
        data = dataset.read_bytes()
        value = dict(self.value, data_sha256=fingerprint(data), data_bytes=len(data))
        queue = Queue(self.usd.root / "usd/distributed")
        # This fixture runs with the developer shell's permissive umask. A real
        # protected service uses private state/UMask; change only fixture files.
        queue.path.chmod(0o600)
        for name in ("datasets", "results", "credentials", "initializers"):
            (queue.root / name).chmod(0o700)
        if not (queue.root / "credentials/worker.json").is_file():
            queue.add_worker("worker", self.root / "worker-token.json")
        job, _ = self.upload(data, value)
        request = self.call(
            "request",
            {"action": "training.dispatch", "params": {"job": job, "manifest": value}},
        )["request"]
        self.assertIsNone(queue.claim("worker"))
        result = self.approve(request)
        self.assertEqual(result["private_staging_retired"], expect_retired, result)
        self.assertEqual(
            (self.usd.private_staging.base / job).exists(), not expect_retired
        )
        return queue, job, request, result, value

    def completed_fixture(self):
        queue, job, request, result, value = self.queued_fixture()
        claim = queue.claim("worker")
        self.assertEqual(claim["id"], result["job"])
        payload = (
            b"untrusted checkpoint bytes for transfer; never load or activate" * 1300
        )
        digest = fingerprint(payload)
        path = queue.root / "results" / (claim["id"] + "-" + digest + ".pt")
        path.write_bytes(payload)
        path.chmod(0o600)
        queue.complete(claim["id"], "worker", claim["lease"], path.name)
        return queue, job, request, result, value, path, payload

    def test_multichunk_exact_bytes_immutable_finalize_and_no_automatic_approval(self):
        missing = uuid.uuid4().hex
        self.assertEqual(
            self.call("training.stage.status", {"job": missing}),
            {"job": missing, "status": "missing"},
        )
        job, response = self.upload()
        self.assertFalse(response["dispatch_approved"])
        self.assertEqual(response["manifest"], self.value)
        status = self.call("training.stage.status", {"job": job})
        self.assertEqual(status["status"], "staged")
        self.assertEqual(status["offsets"], {"data.sqlite": len(self.data)})
        folder, value = self.usd.dispatch_inputs({"job": job, "manifest": self.value})
        self.assertEqual((folder / "data.sqlite").read_bytes(), self.data)
        self.assertEqual(folder.stat().st_mode & 0o777, 0o700)
        self.assertEqual((folder / "data.sqlite").stat().st_mode & 0o777, 0o400)
        self.assertEqual(value, self.value)
        with self.assertRaisesRegex(Denied, "immutable"):
            self.chunk(job, len(self.data), b"x")
        request = self.call(
            "request",
            {
                "action": "training.dispatch",
                "params": {"job": job, "manifest": self.value},
            },
        )
        self.assertEqual(
            self.call("request.status", {"request": request["request"]})["status"],
            "pending",
        )
        self.assertFalse((self.usd.root / "usd/distributed").exists())

    def test_identity_replay_integrity_and_existing_rate_limit_are_enforced(self):
        params = {"job": uuid.uuid4().hex, "manifest": self.value}
        for uid in (98765, 20002):
            with self.subTest(uid=uid), self.assertRaises(Denied):
                self.call("training.stage.begin", params, uid=uid)
        replay = uuid.uuid4().hex
        self.call("training.stage.begin", params, identifier=replay)
        with self.assertRaisesRegex(Denied, "Wiederholte"):
            self.call("training.stage.begin", params, identifier=replay)
        with patch.object(self.usd, "healthy", return_value={"integrity": False}):
            with self.assertRaisesRegex(Denied, "integrity"):
                self.call("training.stage.status", {"job": params["job"]})
        for _ in range(40):
            try:
                self.call("training.stage.status", {"job": params["job"]})
            except Denied as exc:
                self.assertIn("Anfragelimit", str(exc))
                break
        else:
            self.fail("Protected per-minute limit was bypassed")

    def test_offsets_hashes_filenames_and_declared_sizes_are_closed(self):
        job, manifest_sha = self.begin()
        with self.assertRaisesRegex(Denied, "size changed"):
            self.call(
                "training.stage.finalize", {"job": job, "manifest_sha256": manifest_sha}
            )
        for kwargs in (
            {"sha256": "0" * 64},
            {"file": "../data.sqlite"},
            {"offset": True},
            {"offset": 3},
            {"data": "not base64"},
        ):
            params = {
                "job": job,
                "file": "data.sqlite",
                "offset": 0,
                "data": base64.b64encode(b"x").decode(),
                "sha256": fingerprint(b"x"),
                **kwargs,
            }
            with self.subTest(kwargs=kwargs), self.assertRaises(Denied):
                self.call("training.stage.chunk", params)
        with self.assertRaises(Denied):
            self.chunk(job, 0, b"x" * (CHUNK_BYTES + 1))
        self.chunk(job, 0, b"x")
        with self.assertRaisesRegex(Denied, "offset"):
            self.chunk(job, 0, b"x")
        self.assertEqual(
            self.call("training.stage.status", {"job": job})["offsets"]["data.sqlite"],
            1,
        )

    def test_tamper_symlink_hardlink_and_private_permission_changes_fail_closed(self):
        job, _ = self.upload()
        folder = self.usd.private_staging.base / job
        data = folder / "data.sqlite"
        data.chmod(0o600)
        data.write_bytes(b"X" + self.data[1:])
        with self.assertRaisesRegex(Denied, "digest changed"):
            self.usd.dispatch_inputs({"job": job, "manifest": self.value})
        data.unlink()
        outside = self.root / "outside"
        outside.write_bytes(self.data)
        outside.chmod(0o600)
        data.symlink_to(outside)
        with self.assertRaisesRegex(Denied, "Symlink"):
            self.call("training.stage.status", {"job": job})
        data.unlink()
        os.link(outside, data)
        with self.assertRaisesRegex(Denied, "Hardlinked"):
            self.call("training.stage.status", {"job": job})
        data.unlink()
        data.write_bytes(self.data)
        data.chmod(0o640)
        with self.assertRaisesRegex(Denied, "Private"):
            self.call("training.stage.status", {"job": job})

    def test_active_reserved_stored_and_per_job_quotas_are_bounded(self):
        with self.assertRaisesRegex(Denied, "32 MiB"):
            self.begin(dict(self.value, data_bytes=MAX_JOB_BYTES + 1))
        for _ in range(4):
            self.begin(dict(self.value, data_bytes=MAX_JOB_BYTES))
        with self.assertRaisesRegex(Denied, "active/reserved"):
            self.begin()
        with patch("ugin.dispatch_staging.MAX_ACTIVE", 8):
            with self.assertRaisesRegex(Denied, "active/reserved"):
                self.begin()
        with patch("ugin.dispatch_staging.MAX_JOBS", 4):
            with self.assertRaisesRegex(Denied, "Stored staging"):
                self.begin()
        files = list(self.usd.private_staging.base.glob("*/data.sqlite"))
        self.assertEqual(sum(p.stat().st_size for p in files), 0)

    def test_production_ancestor_and_group_write_constraints_are_not_bypassed(self):
        job, _ = self.begin()
        self.usd.private_staging.production = True
        with self.assertRaisesRegex(Denied, "Root-controlled staging ancestors"):
            self.call("training.stage.status", {"job": job})
        self.usd.private_staging.production = False
        self.usd.private_staging.base.chmod(0o770)
        with self.assertRaisesRegex(Denied, "boundary"):
            self.call("training.stage.status", {"job": job})
        self.usd.private_staging.base.chmod(0o700)

    def test_dataset_batch_status_is_bounded_read_only_and_uses_protected_lookup(self):
        folder = self.usd.root / "usd/datasets"
        folder.mkdir(mode=0o700)
        ids = [uuid.uuid4().hex for _ in range(2)]
        examples = [{"manual_fixture": True}]
        for identifier, status in zip(ids, ("active", "revoked")):
            (folder / (identifier + ".json")).write_text(
                json.dumps(
                    {
                        "id": identifier,
                        "status": status,
                        "examples": examples,
                        "approval": {"digest": digest(examples)},
                    }
                )
            )
        result = self.call("datasets.check", {"ids": ids})
        self.assertEqual(
            result,
            {
                "datasets": [
                    {"id": identifier, "status": status, "digest": digest(examples)}
                    for identifier, status in zip(ids, ("active", "revoked"))
                ]
            },
        )
        for values in (
            [],
            ids * 2,
            [uuid.uuid4().hex for _ in range(257)],
            ["../secret"],
            [uuid.uuid4().hex],
        ):
            with self.subTest(count=len(values)), self.assertRaises(Denied):
                self.call("datasets.check", {"ids": values})
        with self.assertRaises(Denied):
            self.call("datasets.check", {"ids": ids}, uid=20002)
        record = folder / (ids[0] + ".json")
        altered = json.loads(record.read_text())
        altered["examples"].append({"changed": True})
        record.write_text(json.dumps(altered))
        with self.assertRaisesRegex(Denied, "Integritätsfehler"):
            self.call("datasets.check", {"ids": ids})

    def test_real_unix_peer_roundtrip_uses_fixed_existing_message_limit(self):
        self.usd.brain_uid = os.getuid()
        socket = self.root / "socket"
        stop, errors = threading.Event(), []

        def server():
            try:
                serve(socket, self.usd.handle, stop, mode=0o600)
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=server, daemon=True)
        thread.start()
        try:
            self.assertTrue(wait_until_accepting(socket, timeout=3))
            self.assertTrue(socket.exists())
            job = uuid.uuid4().hex
            begin = rpc(
                socket, "training.stage.begin", {"job": job, "manifest": self.value}
            )
            for offset in range(0, len(self.data), CHUNK_BYTES):
                chunk = self.data[offset : offset + CHUNK_BYTES]
                result = rpc(
                    socket,
                    "training.stage.chunk",
                    {
                        "job": job,
                        "file": "data.sqlite",
                        "offset": offset,
                        "data": base64.b64encode(chunk).decode(),
                        "sha256": fingerprint(chunk),
                    },
                )
                self.assertEqual(result["next_offset"], offset + len(chunk))
            response = rpc(
                socket,
                "training.stage.finalize",
                {"job": job, "manifest_sha256": begin["manifest_sha256"]},
            )
            self.assertEqual(response["status"], "staged")
            pending = rpc(
                socket,
                "request",
                {
                    "action": "training.dispatch",
                    "params": {"job": job, "manifest": self.value},
                },
            )
            self.assertEqual(
                rpc(socket, "request.status", {"request": pending["request"]})[
                    "status"
                ],
                "pending",
            )
            self.assertEqual(
                (self.usd.private_staging.base / job / "data.sqlite").read_bytes(),
                self.data,
            )
        finally:
            stop.set()
            thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])

    @unittest.skipUnless(
        importlib.util.find_spec("torch"),
        "Approved queue validates model configuration with optional Torch",
    )
    def test_results_require_approved_owner_binding_and_preserve_quarantine(self):
        queue, stage, request, receipt, value, path, payload = self.completed_fixture()
        info = self.call("training.result.info", {"request": request})
        self.assertEqual(info["bytes"], len(payload))
        self.assertEqual(info["manifest"], value)
        self.assertEqual(info["job"], receipt["job"])
        self.assertTrue(info["result_requires_assessment"])
        received = bytearray()
        for offset in range(0, len(payload), CHUNK_BYTES):
            chunk = self.call(
                "training.result.chunk",
                {
                    "request": request,
                    "offset": offset,
                    "length": min(CHUNK_BYTES, len(payload) - offset),
                    "sha256": info["sha256"],
                },
            )
            received.extend(base64.b64decode(chunk["data"]))
            self.assertEqual(chunk["next_offset"], len(received))
        self.assertEqual(bytes(received), payload)
        with self.assertRaises(Denied):
            self.call("training.result.info", {"request": request}, uid=20002)
        self.usd.brain_uid = 30003
        with self.assertRaisesRegex(Denied, "owned by this requester"):
            self.call("training.result.info", {"request": request}, uid=30003)
        self.usd.brain_uid = 10001
        with self.assertRaisesRegex(Denied, "bounds or digest"):
            self.call(
                "training.result.chunk",
                {"request": request, "offset": 0, "length": 1, "sha256": "0" * 64},
            )
        path.write_bytes(b"X" + payload[1:])
        with self.assertRaisesRegex(Denied, "checksum"):
            self.call("training.result.info", {"request": request})
        self.assertFalse((self.config / "runtime/active.json").exists())

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "Approved queue uses optional Torch"
    )
    def test_result_state_path_spec_and_size_changes_are_rejected(self):
        queue, stage, request, receipt, value, path, payload = self.completed_fixture()
        with queue.connect() as db:
            db.execute("UPDATE jobs SET state='leased' WHERE id=?", (receipt["job"],))
        with self.assertRaisesRegex(Denied, "not completed"):
            self.call("training.result.info", {"request": request})
        with queue.connect() as db:
            db.execute(
                "UPDATE jobs SET state='completed' WHERE id=?", (receipt["job"],)
            )
        path.unlink()
        outside = self.root / "outside-result"
        outside.write_bytes(payload)
        path.symlink_to(outside)
        with self.assertRaisesRegex(Denied, "Symlink"):
            self.call("training.result.info", {"request": request})
        path.unlink()
        with path.open("wb") as stream:
            stream.truncate(
                MAX_RESULT_BYTES + 1
            )  # Sparse metadata only; rejected before hashing.
        path.chmod(0o600)
        with self.assertRaisesRegex(Denied, "bounded result"):
            self.call("training.result.info", {"request": request})
        path.write_bytes(payload)
        with queue.connect() as db:
            spec = json.loads(
                db.execute(
                    "SELECT spec FROM jobs WHERE id=?", (receipt["job"],)
                ).fetchone()[0]
            )
            spec["steps"] += 1
            db.execute(
                "UPDATE jobs SET spec=? WHERE id=?", (json.dumps(spec), receipt["job"])
            )
        with self.assertRaisesRegex(Denied, "approved manifest"):
            self.call("training.result.info", {"request": request})

    @unittest.skipUnless(
        importlib.util.find_spec("torch"),
        "Durable queue validation uses optional Torch",
    )
    def test_more_than_16_executed_dispatches_retire_only_verified_duplicate_staging(
        self,
    ):
        for _ in range(18):
            # Quota regression covers 18 independent owner approvals. Rate-limit
            # behavior is covered separately; avoid a 27-minute fixture wait.
            self.usd.rates.clear()
            queue, job, request, receipt, value = self.queued_fixture()
            claim = queue.claim("worker")
            queue.complete(claim["id"], "worker", claim["lease"], "fixture.pt")
            self.assertEqual(
                self.call("request.status", {"request": request})["dispatch"]["state"],
                "completed",
            )
            self.assertEqual(
                self.call("training.stage.status", {"job": job})["status"], "missing"
            )
            with self.assertRaisesRegex(Denied, "immutable dispatch request"):
                self.call("training.stage.begin", {"job": job, "manifest": value})
        self.assertEqual(
            [p.name for p in self.usd.private_staging.base.iterdir()], [".lock"]
        )
        with queue.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 18)

    def test_optional_initializer_is_bound_and_finalized_with_the_dataset(self):
        initializer = (
            b"Opaque initializer bytes; queue validates format before dispatch"
        )
        value = dict(
            self.value,
            initialize_bytes=len(initializer),
            initialize_sha256=fingerprint(initializer),
        )
        job, manifest_sha = self.begin(value)
        for offset in range(0, len(self.data), CHUNK_BYTES):
            self.chunk(job, offset, self.data[offset : offset + CHUNK_BYTES])
        with self.assertRaisesRegex(Denied, "size changed"):
            self.call(
                "training.stage.finalize", {"job": job, "manifest_sha256": manifest_sha}
            )
        self.chunk(job, 0, initializer, filename="initialize.npz")
        self.call(
            "training.stage.finalize", {"job": job, "manifest_sha256": manifest_sha}
        )
        folder, stored = self.usd.dispatch_inputs({"job": job, "manifest": value})
        self.assertEqual(stored, value)
        self.assertEqual((folder / "initialize.npz").read_bytes(), initializer)
        self.assertEqual((folder / "initialize.npz").stat().st_mode & 0o777, 0o400)

    def test_abort_cleans_owned_unused_staging_but_refuses_live_approval(self):
        job, _ = self.begin()
        self.chunk(job, 0, b"part")
        with self.assertRaises(Denied):
            self.call("training.stage.abort", {"job": job}, uid=20002)
        self.assertEqual(
            self.call("training.stage.abort", {"job": job}),
            {"job": job, "status": "aborted"},
        )
        self.assertEqual(
            self.call("training.stage.abort", {"job": job}),
            {"job": job, "status": "missing"},
        )
        job, _ = self.upload()
        request = self.call(
            "request",
            {
                "action": "training.dispatch",
                "params": {"job": job, "manifest": self.value},
            },
        )["request"]
        with self.assertRaisesRegex(Denied, "live dispatch"):
            self.call("training.stage.abort", {"job": job})
        self.usd.approvals.reject(request, 0)
        self.assertEqual(
            self.call("training.stage.abort", {"job": job})["status"], "aborted"
        )
        with self.assertRaisesRegex(Denied, "immutable dispatch"):
            self.call("training.stage.begin", {"job": job, "manifest": self.value})

    @unittest.skipUnless(
        importlib.util.find_spec("torch"),
        "Durable queue validation uses optional Torch",
    )
    def test_retirement_keeps_stage_if_durable_queue_copy_changes(self):
        with patch.object(
            self.usd.private_staging,
            "retire",
            side_effect=Denied("fixture retains stage"),
        ):
            queue, job, request, receipt, value = self.queued_fixture(
                expect_retired=False
            )
        stage = self.usd.private_staging.base / job
        copied = queue.root / "datasets" / (value["data_sha256"] + ".sqlite")
        good = copied.read_bytes()
        copied.write_bytes(b"X" + good[1:])
        with self.assertRaisesRegex(Denied, "digest changed"):
            self.usd.private_staging.retire(job, request)
        self.assertTrue(stage.is_dir())
        copied.write_bytes(good)
        original_cleanup = self.usd.private_staging.cleanup_retired
        calls = []

        def interrupted_cleanup():
            calls.append(True)
            if len(calls) == 2:
                raise OSError(
                    "fixture interrupts deletion after durable retirement rename"
                )
            original_cleanup()

        with patch.object(
            self.usd.private_staging, "cleanup_retired", side_effect=interrupted_cleanup
        ):
            with self.assertRaises(OSError):
                self.usd.private_staging.retire(job, request)
        self.assertFalse(stage.exists())
        self.assertTrue((self.usd.private_staging.base / (".retired-" + job)).is_dir())
        self.assertEqual(
            self.call("training.stage.status", {"job": job})["status"], "missing"
        )
        self.assertFalse((self.usd.private_staging.base / (".retired-" + job)).exists())
        self.assertEqual(
            self.call("request.status", {"request": request})["dispatch"]["job"],
            receipt["job"],
        )

    @unittest.skipUnless(
        importlib.util.find_spec("torch"),
        "Actual client model configuration uses optional Torch",
    )
    def test_real_client_socket_recovers_lost_replies_and_receives_only_bound_result(
        self,
    ):
        from ugin import dispatch_client as client
        from ugin.trainservice import read

        self.usd.brain_uid = os.getuid()
        socket = self.root / "client.sock"
        stop, errors = threading.Event(), []

        def server():
            try:
                serve(socket, self.usd.handle, stop, mode=0o600)
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=server, daemon=True)
        thread.start()
        try:
            self.assertTrue(wait_until_accepting(socket, timeout=3))
            self.assertTrue(socket.exists())
            config = self.root / "model.json"
            config.write_text(json.dumps(self.value["config"]))
            data = self.root / "client-data.sqlite"
            data.write_bytes(self.data)
            home = self.root / "client"
            client.prepare(home, data, config, "worker", 1)
            lost = set()

            def lossy(endpoint, operation, params):
                response = rpc(endpoint, operation, params)
                if (
                    operation.endswith(("begin", "chunk", "finalize"))
                    and operation not in lost
                ):
                    lost.add(operation)
                    raise OSError("actual server committed; test discards response")
                return response

            clock = 1000000
            for _ in range(20):
                clock += 3
                with patch.object(client, "time", SimpleNamespace(time=lambda: clock)):
                    try:
                        state = client.advance(home, str(socket), lossy)
                    except OSError:
                        self.assertEqual(
                            read(home / "state.json")["phase"], "uncertain"
                        )
                        continue
                if state["status"] == "prepared":
                    break
            else:
                self.fail("Actual socket transfer never recovered")
            self.assertEqual(len(lost), 3)
            staged, stored = self.usd.private_staging.finalized(state["params"]["job"])
            self.assertEqual((staged / "data.sqlite").read_bytes(), self.data)
            queue, stage, request, receipt, value, path, payload = (
                self.completed_fixture()
            )
            output = self.root / "received"
            output.mkdir()
            destination = output / "candidate.pt"
            for _ in range(8):
                clock += 3
                with patch.object(client, "time", SimpleNamespace(time=lambda: clock)):
                    complete = client.receive(
                        output,
                        str(socket),
                        request,
                        destination,
                        expected_job=receipt["job"],
                        expected_manifest=value,
                    )
                if complete:
                    break
            self.assertTrue(complete)
            self.assertEqual(destination.read_bytes(), payload)
            self.assertFalse((self.config / "runtime/active.json").exists())
        finally:
            stop.set()
            thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()

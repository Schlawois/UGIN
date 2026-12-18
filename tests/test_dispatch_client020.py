"""Transport recovery fixtures; actual worker/peer approval has separate tests."""

import base64
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ugin import dispatch_client as client
from ugin.dispatch_staging import Staging
from ugin.trainservice import read, write


class DispatchClientTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.service = self.root / "service"
        self.service.mkdir(mode=0o700)
        (self.service / "usd").mkdir(parents=True, mode=0o700)
        self.stage = Staging(self.service)
        self.config = self.root / "config.json"
        self.config.write_text(
            json.dumps({"width": 8, "layers": 1, "heads": 2, "context": 192})
        )
        self.data = self.root / "data.sqlite"
        self.data.write_bytes(b"transport fixture" * 3000)
        self.clock = 1000000

    def tearDown(self):
        self.temp.cleanup()

    def transport(self, socket, operation, params):
        return self.stage.handle(os.getuid(), operation, params)

    def advance(self, folder, transport=None):
        self.clock += 3
        with patch.object(client.time, "time", return_value=self.clock):
            return client.advance(folder, "fixture", transport or self.transport)

    def prepare(self):
        folder = self.root / "transfer"
        client.prepare(folder, self.data, self.config, "local", 1)
        return folder

    def test_staging_recovers_lost_begin_chunk_and_finalize_replies(self):
        folder = self.prepare()
        lost = set()

        def lossy(socket, operation, params):
            response = self.transport(socket, operation, params)
            if (
                operation
                in {
                    "training.stage.begin",
                    "training.stage.chunk",
                    "training.stage.finalize",
                }
                and operation not in lost
            ):
                lost.add(operation)
                raise OSError("deliberately lost reply after committed write")
            return response

        for _ in range(20):
            try:
                state = self.advance(folder, lossy)
            except OSError:
                self.assertEqual(read(folder / "state.json")["phase"], "uncertain")
                continue
            if state["status"] == "prepared":
                break
        else:
            self.fail("Transfer did not finish within its bounded operation count")
        self.assertEqual(len(lost), 3)
        final, manifest = self.stage.finalized(state["params"]["job"])
        self.assertEqual((final / "data.sqlite").read_bytes(), self.data.read_bytes())
        self.assertEqual(manifest, state["params"]["manifest"])
        self.assertFalse((self.service / "usd/distributed").exists())

    def test_changed_source_and_wrong_acknowledgement_fail_closed(self):
        folder = self.prepare()
        self.advance(folder)
        self.data.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.advance(folder)

    def result_fixture(self):
        payload = b"checkpoint transport fixture" * 3000
        expected = hashlib.sha256(payload).hexdigest()
        job, request = "a" * 32, "b" * 32
        manifest = {"explicit": "test manifest, no approval assertion"}

        def result(socket, operation, params):
            if operation == "training.result.info":
                return {
                    "job": job,
                    "sha256": expected,
                    "bytes": len(payload),
                    "manifest": manifest,
                }
            self.assertEqual(params["sha256"], expected)
            offset = params["offset"]
            piece = payload[offset : offset + params["length"]]
            return {
                "job": job,
                "sha256": expected,
                "offset": offset,
                "next_offset": offset + len(piece),
                "data": base64.b64encode(piece).decode(),
            }

        return payload, expected, job, request, manifest, result

    def test_result_recovers_uncommitted_tail_and_final_rename(self):
        folder = self.root / "receive"
        folder.mkdir()
        destination = folder / "result.pt"
        payload, expected, job, request, manifest, transport = self.result_fixture()

        def receive():
            self.clock += 3
            with patch.object(client.time, "time", return_value=self.clock):
                return client.receive(
                    folder,
                    "fixture",
                    request,
                    destination,
                    transport,
                    expected_job=job,
                    expected_manifest=manifest,
                )

        self.assertFalse(receive())
        destination.with_suffix(".incoming").write_bytes(b"uncommitted local tail")
        for _ in range(8):
            if receive():
                break
        else:
            self.fail("Bounded result transfer did not finish")
        self.assertEqual(destination.read_bytes(), payload)
        state = read(folder / "incoming-result.json")
        state["offset"] = 0  # Simulate crash after rename, before cursor commit.
        write(folder / "incoming-result.json", state)
        self.assertTrue(receive())
        self.assertEqual(hashlib.sha256(destination.read_bytes()).hexdigest(), expected)
        destination.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "checkpoint differs"):
            receive()

    def test_result_manifest_mismatch_never_creates_candidate(self):
        folder = self.root / "receive"
        folder.mkdir()
        _, _, job, request, manifest, transport = self.result_fixture()
        with self.assertRaisesRegex(ValueError, "concrete USD approval"):
            client.receive(
                folder,
                "fixture",
                request,
                folder / "result.pt",
                transport,
                expected_job=job,
                expected_manifest=manifest | {"changed": True},
            )
        self.assertFalse((folder / "result.pt").exists())


if __name__ == "__main__":
    unittest.main()

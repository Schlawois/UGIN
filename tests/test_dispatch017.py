import importlib.util
import json
import unittest
from unittest.mock import patch

import test_expansion015 as fixtures
from ugin.common import Denied, atomic_write, canonical
from ugin.dispatch_round import advance


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional training dependency")
class DispatchRoundTests(unittest.TestCase):
    setUp = fixtures.ArchitectureDispatchTests.setUp
    tearDown = fixtures.ArchitectureDispatchTests.tearDown
    setup_service = fixtures.ArchitectureDispatchTests.setup_service
    call = fixtures.ArchitectureDispatchTests.call

    def setup_round(self):
        service, queue, params = self.setup_service()
        root = self.root / "round"
        root.mkdir()
        atomic_write(
            root / "state.json",
            canonical({"schema": 1, "status": "prepared", "params": params}),
        )

        def transport(socket, op, params):
            return self.call(service, 10001, op, params)

        return service, queue, root, transport

    def approve(self, service, request):
        session = self.call(service, 0, "admin.open")["session"]
        pending = self.call(service, 0, "admin.pending", {"session": session})[0]
        code = self.call(
            service, 0, "admin.challenge", {"session": session, "request": request}
        )["code"]
        return self.call(
            service,
            0,
            "admin.confirm",
            dict(session=session, request=request, code=code, digest=pending["digest"]),
        )

    def test_resume_approval_and_quarantine_without_duplicate_jobs(self):
        service, queue, root, transport = self.setup_round()
        with patch.object(service, "healthy", return_value={"integrity": True}):
            state = advance(root, "unused", transport)
            self.assertEqual(state["status"], "awaiting_approval")
            self.assertIsNone(queue.claim("windows"))
            self.assertEqual(
                advance(root, "unused", transport)["status"], "awaiting_approval"
            )
            result = self.approve(service, state["request"])
            self.assertEqual(
                advance(root, "unused", transport)["dispatch"]["job"], result["job"]
            )
            claim = queue.claim("windows")
            self.assertEqual(advance(root, "unused", transport)["status"], "running")
            queue.complete(claim["id"], "windows", claim["lease"], "fixture.pt")
            self.assertEqual(
                advance(root, "unused", transport)["status"], "quarantined"
            )
            self.assertEqual(
                advance(root, "unused", transport)["status"], "quarantined"
            )
            with queue.connect() as db:
                self.assertEqual(
                    db.execute("SELECT count(*) FROM jobs").fetchone()[0], 1
                )
            with self.assertRaises(Denied):
                self.call(
                    service, 20002, "request.status", {"request": state["request"]}
                )
            self.assertFalse((self.config / "runtime/active.json").exists())

    def test_timeout_is_terminal_and_never_resubmits(self):
        service, queue, root, transport = self.setup_round()
        with patch.object(service, "healthy", return_value={}):
            state = advance(root, "unused", transport)
            service.approvals.db.execute(
                "UPDATE requests SET expires=0 WHERE id=?", (state["request"],)
            )
            self.assertEqual(advance(root, "unused", transport)["status"], "rejected")
            self.assertEqual(advance(root, "unused", transport)["status"], "rejected")
            self.assertIsNone(queue.claim("windows"))

    def test_lost_reply_never_repeats_request(self):
        service, queue, root, transport = self.setup_round()

        def lost(socket, op, params):
            transport(socket, op, params)
            raise ConnectionError("reply lost")

        with patch.object(service, "healthy", return_value={}):
            with self.assertRaises(ConnectionError):
                advance(root, "unused", lost)
            self.assertEqual(
                json.loads((root / "state.json").read_text())["status"],
                "request_inflight",
            )
            with self.assertRaisesRegex(RuntimeError, "uncertain"):
                advance(root, "unused", transport)
            self.assertEqual(
                service.approvals.db.execute(
                    "SELECT count(*) FROM requests"
                ).fetchone()[0],
                1,
            )
            self.assertIsNone(queue.claim("windows"))

    def test_owner_rejection_and_missing_receipt_fail_closed(self):
        service, queue, root, transport = self.setup_round()
        with patch.object(service, "healthy", return_value={}):
            state = advance(root, "unused", transport)
            session = self.call(service, 0, "admin.open")["session"]
            self.call(
                service,
                0,
                "admin.reject",
                {"session": session, "request": state["request"]},
            )
            self.assertEqual(advance(root, "unused", transport)["status"], "rejected")
            self.assertIsNone(queue.claim("windows"))
            request = self.call(
                service,
                10001,
                "request",
                {"action": "training.dispatch", "params": state["params"]},
            )["request"]
            self.approve(service, request)
            (service.root / "usd/dispatch-receipts" / (request + ".json")).unlink()
            with self.assertRaisesRegex(Denied, "Missing dispatch receipt"):
                self.call(service, 10001, "request.status", {"request": request})

    def test_prepare_snapshots_inputs_once(self):
        from ugin.dispatch_round import prepare

        service, queue, params = self.setup_service()
        root = self.root / "prepared"
        state = prepare(
            root, self.config, self.root / "data.sqlite", self.cfgpath, "windows", 1
        )
        self.assertEqual(state["status"], "prepared")
        self.assertEqual(
            state["params"]["manifest"]["data_sha256"],
            params["manifest"]["data_sha256"],
        )
        self.assertIsNone(queue.claim("windows"))
        with self.assertRaises(FileExistsError):
            prepare(
                root, self.config, self.root / "data.sqlite", self.cfgpath, "windows", 1
            )


if __name__ == "__main__":
    unittest.main()

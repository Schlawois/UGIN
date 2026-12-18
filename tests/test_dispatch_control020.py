"""Own-request withdrawal and execution races; no real host installation used."""

import importlib.util
import threading
import unittest
from unittest.mock import patch

import test_expansion015 as fixtures

from ugin.common import Denied
from ugin.learner_dispatch import control_attempt
from ugin.modelnet import Queue
from ugin.trainservice import read, write


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional model setup fixture")
class DispatchControlTests(unittest.TestCase):
    setUp = fixtures.ArchitectureDispatchTests.setUp
    tearDown = fixtures.ArchitectureDispatchTests.tearDown
    setup_service = fixtures.ArchitectureDispatchTests.setup_service
    call = fixtures.ArchitectureDispatchTests.call

    def request(self, service, params):
        return self.call(
            service, 10001, "request", {"action": "training.dispatch", "params": params}
        )["request"]

    def confirm(self, service, identifier):
        session = self.call(service, 0, "admin.open")["session"]
        pending = self.call(service, 0, "admin.pending", {"session": session})
        item = next(row for row in pending if row["id"] == identifier)
        code = self.call(
            service, 0, "admin.challenge", {"session": session, "request": identifier}
        )["code"]
        return self.call(
            service,
            0,
            "admin.confirm",
            {
                "session": session,
                "request": identifier,
                "code": code,
                "digest": item["digest"],
            },
        )

    def test_owner_can_withdraw_pending_permission_without_approval(self):
        service, queue, params = self.setup_service()
        with patch.object(service, "healthy", return_value={"integrity": True}):
            identifier = self.request(service, params)
            result = self.call(
                service,
                10001,
                "training.control",
                {"request": identifier, "desired": "stop"},
            )
            self.assertEqual(result["status"], "abgelehnt")
            self.assertEqual(service.approvals.row(identifier)["status"], "abgelehnt")
            self.assertEqual(
                self.call(
                    service,
                    10001,
                    "training.control",
                    {"request": identifier, "desired": "stop"},
                )["status"],
                "abgelehnt",
            )
            with self.assertRaises(Denied):
                self.call(
                    service,
                    10001,
                    "training.control",
                    {"request": identifier, "desired": "run"},
                )
        with queue.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM jobs").fetchone()[0], 0)

    def test_stop_during_actual_admin_execution_is_not_lost(self):
        service, queue, params = self.setup_service()
        entered, released = threading.Event(), threading.Event()
        failures = []
        original = Queue.submit

        def delayed(instance, *args, **kwargs):
            entered.set()
            if not released.wait(10):
                raise RuntimeError("Test did not release actual queue submission")
            return original(instance, *args, **kwargs)

        with patch.object(service, "healthy", return_value={"integrity": True}):
            identifier = self.request(service, params)

            def approve():
                try:
                    self.confirm(service, identifier)
                except BaseException as error:
                    failures.append(error)

            with patch.object(Queue, "submit", delayed):
                admin = threading.Thread(target=approve)
                admin.start()
                try:
                    self.assertTrue(entered.wait(10))
                    self.assertEqual(
                        service.approvals.row(identifier)["status"], "executing"
                    )
                    result = self.call(
                        service,
                        10001,
                        "training.control",
                        {"request": identifier, "desired": "stop"},
                    )
                    self.assertEqual(result["status"], "awaiting_dispatch_commit")
                finally:
                    released.set()
                    admin.join(timeout=15)
            self.assertFalse(admin.is_alive())
            self.assertEqual(failures, [])
            self.assertEqual(service.approvals.row(identifier)["status"], "ausgeführt")
            with queue.connect() as db:
                row = db.execute("SELECT id,state FROM jobs").fetchone()
            self.assertEqual(row[1], "cancelled")
            self.assertIsNone(queue.claim("windows"))
            with self.assertRaises(ValueError):
                queue.control(row[0], "run")

    def test_pause_stop_remain_available_when_integrity_fails_but_resume_does_not(self):
        service, queue, params = self.setup_service()
        with patch.object(service, "healthy", return_value={"integrity": True}):
            identifier = self.request(service, params)
            self.confirm(service, identifier)
        with patch.object(
            service, "healthy", side_effect=Denied("Test integrity failure")
        ):
            paused = self.call(
                service,
                10001,
                "training.control",
                {"request": identifier, "desired": "pause"},
            )
            self.assertEqual(paused["desired"], "pause")
            with self.assertRaises(Denied):
                self.call(
                    service,
                    10001,
                    "training.control",
                    {"request": identifier, "desired": "run"},
                )
            stopped = self.call(
                service,
                10001,
                "training.control",
                {"request": identifier, "desired": "stop"},
            )
            self.assertEqual(stopped["state"], "cancelled")
        with patch.object(service, "healthy", return_value={"integrity": True}):
            with self.assertRaises(Denied):
                self.call(
                    service,
                    10002,
                    "training.control",
                    {"request": identifier, "desired": "stop"},
                )
        self.assertIsNone(queue.claim("windows"))

    def test_coordinator_persists_unconfirmed_stop_and_retries_only_same_job(self):
        attempt = self.root / "coordinator"
        (attempt / "dispatch").mkdir(parents=True)
        write(
            attempt / "dispatch/state.json", {"status": "running", "request": "a" * 32}
        )
        calls = []

        def transport(socket, operation, params):
            calls.append((operation, dict(params)))
            if len(calls) == 1:
                raise OSError("Test lost acknowledgement")
            return {"status": "controlled", "state": "cancelled"}

        with self.assertRaises(OSError):
            control_attempt(attempt, "stop", "unused", transport)
        self.assertIs(read(attempt / "owner-control.json")["confirmed"], False)
        control_attempt(attempt, "stop", "unused", transport)
        self.assertIs(read(attempt / "owner-control.json")["confirmed"], True)
        control_attempt(attempt, "stop", "unused", transport)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])


if __name__ == "__main__":
    unittest.main()

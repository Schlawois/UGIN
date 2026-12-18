"""P0.1/P0.2: interrupted dispatch executions and stop recovery.

Regressions for work/handoff-2026-10-25/server-repro.py. An injected
BaseException models process death at each commit boundary of
DispatchUSD.execute; it is not an OS power-loss test.
"""

import importlib.util
import json
import unittest
from unittest.mock import patch

import test_dispatch_control020 as control

from ugin.learner_dispatch import confirmed_effect, control_attempt
from ugin.modelnet import Queue
from ugin.security import ApprovalDB
from ugin.trainservice import read, write


class SimulatedCrash(BaseException):
    pass


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional model setup fixture")
class DispatchRecoveryTests(unittest.TestCase):
    setUp = control.DispatchControlTests.setUp
    tearDown = control.DispatchControlTests.tearDown
    setup_service = control.DispatchControlTests.setup_service
    call = control.DispatchControlTests.call
    request = control.DispatchControlTests.request
    confirm = control.DispatchControlTests.confirm

    def reopen(self, service):
        service.approvals.db.close()
        service.approvals = ApprovalDB(service.root / "usd")

    def states(self, queue):
        with queue.connect() as db:
            return [row[0] for row in db.execute("SELECT state FROM jobs")]

    def stop(self, service, request):
        return self.call(
            service, 10001, "training.control", {"request": request, "desired": "stop"}
        )

    def test_stop_saved_before_receipt_prevents_claim_and_survives_crash(self):
        service, queue, params = self.setup_service()
        seen = {}
        with patch.object(service, "healthy", return_value={"integrity": True}):
            request = self.request(service, params)
            submit = Queue.submit

            def interrupted(instance, *args, **kwargs):
                submit(instance, *args, **kwargs)
                seen["stop"] = self.stop(service, request)
                seen["claimed"] = queue.claim("windows")
                raise SimulatedCrash("after queue commit, before receipt")

            with patch.object(Queue, "submit", interrupted):
                with self.assertRaises(SimulatedCrash):
                    self.confirm(service, request)
            self.assertEqual(seen["stop"]["status"], "awaiting_dispatch_commit")
            self.assertIsNone(seen["claimed"], "prepared job must not be claimable")
            self.assertEqual(self.states(queue), ["prepared"])
            self.reopen(service)
            self.assertEqual(
                service.approvals.row(request)["status"], "unbekannt_nach_abbruch"
            )
            result = self.stop(service, request)
            self.assertEqual(result["status"], "controlled")
            self.assertEqual(result["state"], "cancelled")
            self.assertTrue(confirmed_effect("stop", result))
            self.assertEqual(self.states(queue), ["cancelled"])
            self.assertIsNone(queue.claim("windows"))
            # Stop stays idempotent and nothing can resume the closed request.
            self.assertEqual(self.stop(service, request)["state"], "cancelled")
            with self.assertRaises(Exception):
                self.call(
                    service,
                    10001,
                    "training.control",
                    {"request": request, "desired": "run"},
                )

    def test_crash_after_receipt_before_finish_stop_cancels_bound_job(self):
        service, queue, params = self.setup_service()
        with patch.object(service, "healthy", return_value={"integrity": True}):
            request = self.request(service, params)
            execute = service.execute

            def interrupted(*args, **kwargs):
                execute(*args, **kwargs)
                raise SimulatedCrash("after receipt, before approval finish")

            with patch.object(service, "execute", interrupted):
                with self.assertRaises(SimulatedCrash):
                    self.confirm(service, request)
            self.assertEqual(self.states(queue), ["queued"])
            self.reopen(service)
            result = self.stop(service, request)
            self.assertEqual(result["approval_status"], "unbekannt_nach_abbruch")
            self.assertEqual(result["state"], "cancelled")
            self.assertEqual(self.states(queue), ["cancelled"])
            self.assertIsNone(queue.claim("windows"))

    def test_crash_before_queue_insert_reports_never_published(self):
        service, queue, params = self.setup_service()
        with patch.object(service, "healthy", return_value={"integrity": True}):
            request = self.request(service, params)

            def interrupted(instance, *args, **kwargs):
                raise SimulatedCrash("before queue insert")

            with patch.object(Queue, "submit", interrupted):
                with self.assertRaises(SimulatedCrash):
                    self.confirm(service, request)
            self.reopen(service)
            result = self.stop(service, request)
            self.assertEqual(result["state"], "never_published")
            self.assertTrue(confirmed_effect("stop", result))
            self.assertEqual(self.states(queue), [])

    def test_legacy_unbound_job_requires_inspection_and_is_untouched(self):
        service, queue, params = self.setup_service()
        with patch.object(service, "healthy", return_value={"integrity": True}):
            request = self.request(service, params)
            submit = Queue.submit

            def legacy(instance, *args, **kwargs):
                kwargs.pop("request", None)
                kwargs["publish"] = True
                submit(instance, *args, **kwargs)
                raise SimulatedCrash("legacy insert without binding")

            with patch.object(Queue, "submit", legacy):
                with self.assertRaises(SimulatedCrash):
                    self.confirm(service, request)
            self.reopen(service)
            result = self.stop(service, request)
            self.assertEqual(result["status"], "requires_inspection")
            self.assertFalse(confirmed_effect("stop", result))
            self.assertEqual(self.states(queue), ["queued"])

    def test_request_binding_prevents_duplicate_jobs(self):
        service, queue, params = self.setup_service()
        with patch.object(service, "healthy", return_value={"integrity": True}):
            request = self.request(service, params)
            self.confirm(service, request)
        job = queue.job_for_request(request)
        self.assertEqual(self.states(queue), ["queued"])
        with queue.connect() as db:
            spec = json.loads(
                db.execute("SELECT spec FROM jobs WHERE id=?", (job,)).fetchone()[0]
            )
        data = queue.root / "datasets" / (spec["data_sha256"] + ".sqlite")
        again = queue.submit(
            data, spec["config"], spec["steps"], spec["batch"], request=request
        )
        self.assertEqual(again, job)
        self.assertEqual(len(self.states(queue)), 1)


class ClientConfirmationTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path

        self.temp = tempfile.TemporaryDirectory()
        self.attempt = Path(self.temp.name)
        (self.attempt / "dispatch").mkdir()
        write(
            self.attempt / "dispatch" / "state.json",
            {"status": "requested", "request": "a" * 32},
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_uncertain_replies_stay_unconfirmed_and_retry_same_request(self):
        replies = [
            {"status": "awaiting_dispatch_commit", "desired": "stop"},
            {"status": "unbekannt_nach_abbruch", "desired": "stop"},
            {"status": "controlled", "desired": "stop", "state": "cancelled"},
        ]
        calls = []

        def transport(socket, method, params):
            calls.append((method, params))
            return replies[len(calls) - 1]

        first = control_attempt(self.attempt, "stop", "s", transport)
        self.assertFalse(first["confirmed"])
        second = control_attempt(self.attempt, "stop", "s", transport)
        self.assertFalse(second["confirmed"])
        self.assertTrue(second["requires_inspection"])
        third = control_attempt(self.attempt, "stop", "s", transport)
        self.assertTrue(third["confirmed"])
        # Confirmed stop is not sent again.
        control_attempt(self.attempt, "stop", "s", transport)
        self.assertEqual(len(calls), 3)
        self.assertTrue(
            all(p == {"request": "a" * 32, "desired": "stop"} for _, p in calls)
        )
        self.assertTrue(read(self.attempt / "owner-control.json")["confirmed"])

    def test_pause_confirmation_requires_matching_live_state(self):
        self.assertTrue(
            confirmed_effect(
                "pause", {"status": "controlled", "desired": "pause", "state": "leased"}
            )
        )
        self.assertFalse(
            confirmed_effect(
                "pause",
                {"status": "controlled", "desired": "stop", "state": "cancelled"},
            )
        )
        self.assertFalse(confirmed_effect("pause", {"status": "awaiting_dispatch_commit"}))
        self.assertFalse(confirmed_effect("stop", None))

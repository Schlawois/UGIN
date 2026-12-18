import importlib.util
import json
import shutil
import threading
import unittest
import uuid
from unittest.mock import patch

import test_modelcycle as fixtures
from ugin.cycle_dispatch import DistributedTraining
from ugin.dispatch_service import DispatchUSD
from ugin.modelcycle import run
from ugin.modelnet import Client, Queue, make_server, work_once


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional training dependency")
class DistributedCycleTests(unittest.TestCase):
    setUp = fixtures.CycleTests.setUp
    tearDown = fixtures.CycleTests.tearDown
    setup_lab = fixtures.CycleTests.setup_lab

    def call(self, uid, op, params=None):
        return self.service.handle(
            uid, dict(v=1, id=uuid.uuid4().hex, op=op, params=params or {})
        )

    def setup_network(self):
        self.setup_lab(rounds=2)
        self.service_config = self.root / "service-config"
        shutil.copytree(fixtures.PROJECT / "config", self.service_config)
        self.service = DispatchUSD(
            self.root / "service",
            self.service_config,
            brain_uid=10001,
            admin_uid=0,
            suu_socket="none",
            owner_uid=20002,
        )
        self.queue_home = self.service.root / "usd/distributed"
        self.queue = Queue(self.queue_home)
        self.queue.add_worker("local", self.root / "worker.json")
        self.bridge = DistributedTraining(
            self.service_config,
            self.queue_home,
            "local",
            "test",
            lambda socket, op, params: self.call(10001, op, params),
        )

    def approve(self, request):
        session = self.call(0, "admin.open")["session"]
        pending = self.call(0, "admin.pending", {"session": session})[0]
        code = self.call(
            0, "admin.challenge", {"session": session, "request": request}
        )["code"]
        return self.call(
            0,
            "admin.confirm",
            dict(session=session, request=request, code=code, digest=pending["digest"]),
        )

    def test_two_real_rounds_approval_worker_warmstart_and_independent_audit(self):
        self.setup_network()
        server = make_server(self.queue, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = Client(
                f"http://127.0.0.1:{server.server_port}",
                json.loads((self.root / "worker.json").read_text()),
            )
            with patch.object(
                self.service, "healthy", return_value={"integrity": True}
            ):
                state = run(self.lab, self.registry, distributed=self.bridge)
                for index in range(2):
                    self.assertEqual(state["status"], "awaiting_dispatch")
                    current = state["current"]
                    self.assertIsNone(self.queue.claim("local"))
                    self.assertEqual(
                        run(self.lab, self.registry, distributed=self.bridge)[
                            "current"
                        ],
                        current,
                    )
                    handoff = json.loads(
                        (self.lab / current / "dispatch/state.json").read_text()
                    )
                    self.approve(handoff["request"])
                    outcome = work_once(
                        self.root / f"worker-{index}", client, max_steps=1
                    )
                    self.assertEqual(outcome["status"], "quarantined_not_promoted")
                    state = run(self.lab, self.registry, distributed=self.bridge)
                    self.assertEqual(len(state["rounds"]), index + 1)
                    self.assertFalse(state["rounds"][-1]["passed"])
                self.assertEqual(state["status"], "budget_complete")
                self.assertEqual(len(list(self.lab.glob("round-*"))), 2)
                self.assertFalse((self.registry / "active.json").exists())
                with self.queue.connect() as db:
                    specs = [
                        json.loads(row[0])
                        for row in db.execute("SELECT spec FROM jobs")
                    ]
                self.assertEqual(len(specs), 2)
                self.assertEqual(
                    sum(s["initialize_sha256"] is not None for s in specs), 1
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_rejection_stays_on_same_round_without_local_fallback(self):
        self.setup_network()
        with patch.object(self.service, "healthy", return_value={}):
            state = run(self.lab, self.registry, distributed=self.bridge)
            handoff = json.loads(
                (self.lab / state["current"] / "dispatch/state.json").read_text()
            )
            self.service.approvals.reject(handoff["request"], 0)
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "rejected"):
                    run(self.lab, self.registry, distributed=self.bridge)
            with self.assertRaisesRegex(ValueError, "requires"):
                run(self.lab, self.registry)
            with self.assertRaisesRegex(RuntimeError, "rejected"):
                run(self.lab, self.registry, distributed=self.bridge)
            self.assertIsNone(self.queue.claim("local"))
            self.assertEqual(len(list(self.lab.glob("round-*"))), 1)

    def test_changed_result_rejected_before_any_assessment(self):
        self.setup_network()
        with patch.object(self.service, "healthy", return_value={}):
            state = run(self.lab, self.registry, distributed=self.bridge)
            handoff = json.loads(
                (self.lab / state["current"] / "dispatch/state.json").read_text()
            )
            self.approve(handoff["request"])
            claim = self.queue.claim("local")
            name = claim["id"] + "-" + "0" * 64 + ".pt"
            (self.queue.root / "results" / name).write_bytes(
                b"changed or malicious result"
            )
            self.queue.complete(claim["id"], "local", claim["lease"], name)
            with self.assertRaisesRegex(ValueError, "checksum"):
                run(self.lab, self.registry, distributed=self.bridge)
            self.assertFalse((self.lab / state["current"] / "assessment.json").exists())
            self.assertEqual(len(list(self.lab.glob("round-*"))), 1)

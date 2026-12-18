import json
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from ugin.common import Denied
from ugin.modeldata import prepare as prepare_data
from ugin.researchlab import ResearchLab
from ugin.security import USD, build_manifest
from ugin.studyflow import advance, approved_rows, prepare

PROJECT = Path(__file__).resolve().parent.parent


class ResearchDatasetFlowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.lab = ResearchLab(self.root / "research")
        self.proposal = self.lab.submit(
            {
                "field": "Listensummen",
                "hypothesis": "Die Summe ist kompositionsfähig.",
                "solver": "def solve(x):\n    return sum(x)\n",
                "verifier": "def verify(x, y):\n    return type(y) is int and y == sum(x)\n",
            },
            {"kind": "manual_regression_fixture_not_autonomous_discovery"},
        )
        self.reference = self.root / "reference.json"
        self.reference.write_text(
            json.dumps(
                {
                    "provenance": "Owner integer sum reference, independent test fixture",
                    "cases": [
                        {
                            "family": f"list-length-{n}",
                            "input": list(range(n)),
                            "expected": n * (n - 1) // 2,
                            "wrong": [-1],
                        }
                        for n in range(1, 13)
                    ],
                }
            )
        )
        result = self.lab.evaluate(self.proposal, self.reference)
        self.assertEqual(result["status"], "supported_on_reference")
        self.config = self.root / "config"
        shutil.copytree(PROJECT / "config", self.config)
        build_manifest(
            self.config, [self.config / "core.json", self.config / "policy.json"]
        )
        self.usd = USD(
            self.root / "service",
            self.config,
            brain_uid=10001,
            admin_uid=0,
            owner_uid=20002,
            suu_socket="unused",
        )
        self.healthy = patch.object(
            self.usd, "healthy", return_value={"integrity": True}
        )
        self.healthy.start()
        self.flow = self.root / "flow"
        prepare(self.flow, self.lab.root, self.proposal, self.reference, context=256)
        self.calls = []

    def tearDown(self):
        self.healthy.stop()
        self.usd.approvals.db.close()
        self.temp.cleanup()

    def call(self, uid, op, params=None):
        return self.usd.handle(
            uid, {"v": 1, "id": uuid.uuid4().hex, "op": op, "params": params or {}}
        )

    def transport(self, socket, op, params):
        self.calls.append(op)
        return self.call(10001, op, params)

    def approve(self, request):
        session = self.call(0, "admin.open")["session"]
        pending = self.call(0, "admin.pending", {"session": session})[0]
        code = self.call(
            0, "admin.challenge", {"session": session, "request": request}
        )["code"]
        return self.call(
            0,
            "admin.confirm",
            {
                "session": session,
                "request": request,
                "code": code,
                "digest": pending["digest"],
            },
        )

    def test_exact_research_rows_need_owner_approval_before_training_and_revoke_is_live(
        self,
    ):
        state = advance(self.flow, "usd", self.transport)
        self.assertEqual(state["status"], "awaiting_approval")
        self.assertEqual(approved_rows(self.flow, "usd", self.transport), [])
        self.approve(state["request"])
        state = advance(self.flow, "usd", self.transport)
        self.assertEqual(state["status"], "approved")
        rows = approved_rows(self.flow, "usd", self.transport)
        self.assertEqual(len(rows), 12)
        source, data = self.root / "new-field.jsonl", self.root / "new-field.sqlite"
        from ugin.studydata import rows as curriculum

        source.write_text(
            "".join(json.dumps(row) + "\n" for row in [*curriculum(0), *rows])
        )
        report = prepare_data(source, data, 256)
        self.assertGreater(report["train"], 0)
        self.assertGreater(report["validation"], 0)
        self.assertFalse(state["training_started"])
        path = self.usd.root / "usd/datasets" / (state["request"] + ".json")
        record = json.loads(path.read_text())
        record["status"] = "revoked"
        path.write_text(json.dumps(record))
        with self.assertRaises(Denied):
            approved_rows(self.flow, "usd", self.transport)

    def test_rejection_never_creates_training_material(self):
        state = advance(self.flow, "usd", self.transport)
        session = self.call(0, "admin.open")["session"]
        self.call(0, "admin.reject", {"session": session, "request": state["request"]})
        self.assertEqual(
            advance(self.flow, "usd", self.transport)["status"], "rejected"
        )
        self.assertEqual(approved_rows(self.flow, "usd", self.transport), [])
        self.assertEqual(self.calls.count("request"), 1)

    def test_lost_request_response_is_not_retried_and_inputs_cannot_change(self):
        def lost(socket, op, params):
            self.transport(socket, op, params)
            raise OSError("lost reply after USD accepted request")

        with self.assertRaises(OSError):
            advance(self.flow, "usd", lost)
        self.assertEqual(
            advance(self.flow, "usd", self.transport)["status"], "needs_inspection"
        )
        self.assertEqual(self.calls.count("request"), 1)
        (self.flow / "reference.json").chmod(0o600)
        (self.flow / "reference.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "input changed"):
            advance(self.flow, "usd", self.transport)


if __name__ == "__main__":
    unittest.main()

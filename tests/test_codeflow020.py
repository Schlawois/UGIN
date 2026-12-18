import json
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from ugin.codeflow import advance, inspect, prepare, sha
from ugin.common import Denied
from ugin.maintenance import apply_receipt
from ugin.researchlab import ResearchLab
from ugin.security import USD, build_manifest

PROJECT = Path(__file__).resolve().parent.parent


class CodeFlowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.lab = ResearchLab(self.root / "research")
        self.flow = self.root / "flow"
        self.baseline = self.root / "baseline.py"
        self.source = "def solve(x):\n    return sum(x)\n"
        self.baseline.write_text(self.source)
        self.proposal = {
            "field": "Bounded integer addition",
            "hypothesis": "The solver returns the sum of its input integers.",
            "solver": self.source,
            "verifier": "def verify(x, y):\n    return type(y) is int and y == sum(x)\n",
        }
        self.suite = self.root / "suite.json"
        self.reference = {
            "provenance": "Manual regression fixture; not an autonomous model discovery",
            "cases": [
                {
                    "family": str(n % 3),
                    "input": [n, n + 1],
                    "expected": 2 * n + 1,
                    "wrong": [-1],
                }
                for n in range(6)
            ],
        }
        self.suite.write_text(json.dumps(self.reference))
        self.config = self.root / "config"
        shutil.copytree(PROJECT / "config", self.config)
        build_manifest(
            self.config, [self.config / "core.json", self.config / "policy.json"]
        )
        self.installation = self.root / "installation"
        self.service = USD(
            self.root / "service",
            self.config,
            brain_uid=10001,
            admin_uid=0,
            suu_socket="unused",
            owner_uid=20002,
            installation=self.installation,
        )
        self.healthy = patch.object(
            self.service, "healthy", return_value={"integrity": True}
        )
        self.healthy.start()
        self.calls = []

    def tearDown(self):
        self.healthy.stop()
        self.service.approvals.db.close()
        self.temp.cleanup()

    def call(self, uid, op, params=None):
        return self.service.handle(
            uid, {"v": 1, "id": uuid.uuid4().hex, "op": op, "params": params or {}}
        )

    def transport(self, socket, op, params):
        self.calls.append((op, params))
        return self.call(10001, op, params)

    def prepare(self, require_gain=False, review=True):
        identifier = self.lab.submit(self.proposal, {"kind": "manual_test_fixture"})
        if review:
            report = self.lab.evaluate(identifier, self.suite)
            self.assertEqual(report["status"], "supported_on_reference", report)
        return prepare(
            self.flow,
            self.lab.root,
            identifier,
            self.baseline,
            self.suite,
            "addition",
            require_gain=require_gain,
        )

    def advance(self, transport=None):
        return advance(self.flow, "test-usd", transport or self.transport)

    def approve(self, request):
        session = self.call(0, "admin.open")["session"]
        pending = self.call(0, "admin.pending", {"session": session})
        row = next(item for item in pending if item["id"] == request)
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
                "digest": row["digest"],
            },
        )

    def test_real_comparison_usd_approval_and_separate_admin_apply(self):
        self.prepare()
        state = self.advance()
        self.assertEqual(state["status"], "pending", state)
        self.assertEqual([op for op, _ in self.calls], ["experiment.run", "request"])
        request = self.calls[-1][1]
        self.assertEqual(request["params"]["source"], self.source)
        self.assertEqual(request["params"]["sha256"], sha(self.source.encode()))
        self.assertFalse(self.installation.exists())
        self.assertFalse(state["permissions_granted_by_flow"])
        evidence = json.loads((self.flow / "handoff.json").read_text())
        self.assertEqual(evidence["comparison_sha256"], state["comparison_sha256"])
        self.assertEqual(evidence["request_sha256"], state["request_sha256"])
        self.assertEqual(self.advance()["status"], "pending")
        receipt = self.approve(state["request"])
        self.assertEqual(self.advance()["status"], "awaiting_admin_apply")
        # Explicit administrator step, temporary files only; codeflow never applies it.
        apply_receipt(
            receipt,
            config=self.config,
            installation=self.installation,
            admin_state=self.root / "admin",
            key_path=self.service.root / "usd/approval.key",
            require_root=False,
            service_stopper=lambda: None,
        )
        installed = self.installation / "extensions" / request["params"]["filename"]
        self.assertEqual(installed.read_text(), self.source)
        with self.assertRaises((Denied, FileExistsError)):
            apply_receipt(
                receipt,
                config=self.config,
                installation=self.installation,
                admin_state=self.root / "admin",
                key_path=self.service.root / "usd/approval.key",
                require_root=False,
                service_stopper=lambda: None,
            )
        # Production request.status reads the root-owned administrator journal.
        # This unprivileged fixture records its actually completed temporary apply.
        self.service.approvals.finish(state["request"], "angewendet")
        self.assertEqual(self.advance()["status"], "applied")
        calls = len(self.calls)
        self.assertEqual(self.advance()["status"], "applied")
        self.assertEqual(len(self.calls), calls)
        output = self.call(
            10001, "extension.run", {"filename": installed.name, "input": [4, 7]}
        )
        self.assertEqual(output["output"], 11)
        self.assertIn("Sandbox", output["execution"])

    def test_rejection_and_timeout_are_terminal_without_new_requests(self):
        for rejection in ("abgelehnt", "abgelehnt_timeout"):
            with self.subTest(rejection=rejection):
                self.flow = self.root / rejection
                self.prepare()
                state = self.advance()
                if rejection == "abgelehnt":
                    self.service.approvals.reject(state["request"], 0)
                else:
                    self.service.approvals.db.execute(
                        "UPDATE requests SET expires=0 WHERE id=?", (state["request"],)
                    )
                self.assertEqual(self.advance()["status"], "rejected")
                calls = len(self.calls)
                self.assertEqual(self.advance()["status"], "rejected")
                self.assertEqual(len(self.calls), calls)

    def test_lost_mutating_replies_never_repeat_experiment_or_request(self):
        for lost_op in ("experiment.run", "request"):
            with self.subTest(operation=lost_op):
                self.flow = self.root / lost_op
                self.prepare()

                def lost(socket, op, params):
                    result = self.transport(socket, op, params)
                    if op == lost_op:
                        raise ConnectionError("delivered, reply lost")
                    return result

                state = self.advance(lost)
                self.assertEqual(state["status"], "needs_inspection")
                calls = len(self.calls)
                self.assertEqual(self.advance()["status"], "needs_inspection")
                self.assertEqual(len(self.calls), calls)

    def test_same_source_cannot_claim_gain_and_bad_baseline_never_reaches_usd(self):
        self.prepare(require_gain=True)
        state = self.advance()
        self.assertEqual(state["status"], "rejected")
        self.assertEqual(state["comparison_status"], "correct_without_measured_gain")
        self.assertEqual(self.calls, [])
        self.flow = self.root / "bad-baseline"
        self.baseline.write_text("def solve(x): return -2\n")
        self.prepare()
        self.assertEqual(self.advance()["status"], "rejected")
        self.assertEqual(self.calls, [])

    def test_memorized_reference_answers_fail_fresh_usd_inputs(self):
        lookup = {tuple(c["input"]): c["expected"] for c in self.reference["cases"]}
        self.proposal["solver"] = (
            f"def solve(x):\n    return {lookup!r}.get(tuple(x), -1)\n"
        )
        self.prepare()
        result = self.advance()
        self.assertEqual(result["status"], "rejected", result)
        self.assertEqual([op for op, _ in self.calls], ["experiment.run"])
        self.assertFalse(
            json.loads((self.flow / "experiment.json").read_text())["report"]["passed"]
        )

    def test_false_remote_source_binding_is_not_used_for_an_install_request(self):
        self.prepare()

        def incorrect(socket, op, params):
            response = self.transport(socket, op, params)
            response["report"]["source_sha256"] = "0" * 64
            return response

        state = self.advance(incorrect)
        self.assertEqual(state["status"], "needs_inspection")
        self.assertEqual([op for op, _ in self.calls], ["experiment.run"])
        self.assertIn("compared source/ticket", state["error"])

    def test_input_and_completed_evidence_changes_fail_closed(self):
        self.prepare()
        path = self.flow / "candidate.py"
        path.chmod(0o600)
        path.write_text("def solve(x): return -1\n")
        self.assertEqual(self.advance()["status"], "needs_inspection")
        self.assertEqual(self.calls, [])
        self.flow = self.root / "changed-report"
        self.prepare()
        self.assertEqual(self.advance()["status"], "pending")
        calls = len(self.calls)
        (self.flow / "comparison/report.json").write_text("{}")
        self.assertEqual(self.advance()["status"], "needs_inspection")
        self.assertEqual(len(self.calls), calls)
        with self.assertRaisesRegex(ValueError, "evidence changed"):
            inspect(self.flow)

    def test_read_only_poll_loss_can_retry_without_duplicate_mutations(self):
        self.prepare()
        state = self.advance()

        def offline(socket, op, params):
            self.assertEqual(op, "request.status")
            raise ConnectionError("offline")

        self.assertEqual(self.advance(offline)["status"], "pending")
        self.assertEqual(self.advance()["request"], state["request"])
        self.assertEqual(sum(op == "request" for op, _ in self.calls), 1)
        changed = advance(self.flow, "another-usd", self.transport)
        self.assertEqual(changed["status"], "needs_inspection")

    def test_missing_review_and_mismatched_ticket_mapping_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "supported independent"):
            self.prepare(review=False)
        identifier = self.lab.submit(self.proposal, {"kind": "manual_test_fixture"})
        self.lab.evaluate(identifier, self.suite)
        with self.assertRaisesRegex(ValueError, "owner ticket"):
            prepare(
                self.flow,
                self.lab.root,
                identifier,
                self.baseline,
                self.suite,
                "multiplication",
            )
        self.assertFalse(self.flow.exists())


if __name__ == "__main__":
    unittest.main()

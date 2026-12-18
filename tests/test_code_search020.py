import json
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from ugin.code_search import ORIGIN, digest, grammar, inspect, search
from ugin.codeflow import advance, prepare
from ugin.experiments import program_experiment
from ugin.maintenance import apply_receipt
from ugin.researchlab import ResearchLab
from ugin.security import USD, build_manifest

PROJECT = Path(__file__).resolve().parent.parent
SLOW_ADDITION = """def solve(x):
    result = x[0]
    step = 1 if x[1] >= 0 else -1
    for _ in range(abs(x[1])):
        result += step
    return result
"""


def suite(inputs, function, provenance):
    return {
        "provenance": provenance,
        "cases": [
            {
                "family": str(i % 3),
                "input": item,
                "expected": function(item),
                "wrong": [function(item) + 1],
            }
            for i, item in enumerate(inputs)
        ],
    }


class CodeSearchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.baseline = self.root / "baseline.py"
        self.baseline.write_text(SLOW_ADDITION)
        self.training = self.root / "training.json"
        self.training.write_text(
            json.dumps(
                suite(
                    [[-7, 3], [4, -3], [8, 0], [0, 5], [13, 6], [-11, -9]],
                    sum,
                    "Disclosed owner training examples, independent of final references",
                )
            )
        )
        self.lab = ResearchLab(self.root / "research")

    def tearDown(self):
        self.temp.cleanup()

    def run_search(self, name="search", **kwargs):
        return search(
            self.baseline,
            self.training,
            self.root / name,
            self.lab.root,
            **kwargs,
        )

    def test_real_generated_winner_hidden_reference_gain_and_fresh_usd_request(self):
        hidden = self.root / "held-out.json"
        hidden.write_text(
            json.dumps(
                suite(
                    [[i + 31, 600000 + i * 70000] for i in range(6)],
                    sum,
                    "Final owner reference, withheld during expression synthesis",
                )
            )
        )
        result = self.run_search()
        self.assertEqual(result["status"], "selected_training_correct", result)
        self.assertEqual(result["origin"], ORIGIN)
        self.assertFalse(result["final_reference_read"])
        self.assertEqual(len(result["candidates"]), sum(map(len, grammar().values())))
        self.assertTrue(
            any(row["status"] == "incorrect" for row in result["candidates"])
        )
        self.assertTrue(
            any(row["status"] == "execution_failed" for row in result["candidates"])
        )
        correct = [
            row for row in result["candidates"] if row["status"] == "training_correct"
        ]
        selected = min(
            correct, key=lambda row: (row["median_seconds"], row["source_sha256"])
        )
        self.assertEqual(result["selected"]["index"], selected["index"])
        self.assertEqual(result["baseline_analysis"]["loops"], 1)
        proposal_path = self.lab.root / result["proposal_id"] / "proposal.json"
        proposal = json.loads(proposal_path.read_text())
        self.assertEqual(proposal["origin"]["kind"], ORIGIN)
        self.assertEqual(
            proposal["origin"]["selection_sha256"], result["selection_sha256"]
        )
        generated_source = proposal["proposal"]["solver"]
        self.assertEqual(digest(generated_source.encode()), selected["source_sha256"])
        self.assertEqual(inspect(self.root / "search")["selected"], result["selected"])
        # Two independently generated 16-case USD experiments, including signed
        # inputs; their labels and RNG state were never provided to the search.
        for _ in range(2):
            fresh = program_experiment(generated_source, "addition")
            self.assertTrue(fresh["passed"], fresh)
            self.assertEqual(fresh["cases"], 16)
        review = self.lab.evaluate(result["proposal_id"], hidden)
        self.assertEqual(review["status"], "supported_on_reference", review)
        flow = self.root / "flow"
        prepare(
            flow,
            self.lab.root,
            result["proposal_id"],
            self.baseline,
            hidden,
            "addition",
        )
        config = self.root / "config"
        shutil.copytree(PROJECT / "config", config)
        build_manifest(config, [config / "core.json", config / "policy.json"])
        installation = self.root / "installation"
        service = USD(
            self.root / "service",
            config,
            brain_uid=10001,
            admin_uid=0,
            suu_socket="unused",
            owner_uid=20002,
            installation=installation,
        )
        calls = []

        def transport(socket, op, params):
            calls.append((op, params))
            return service.handle(
                10001, {"v": 1, "id": uuid.uuid4().hex, "op": op, "params": params}
            )

        try:
            with patch.object(service, "healthy", return_value={"integrity": True}):
                state = advance(flow, "test-usd", transport)
            self.assertEqual(state["status"], "pending", state)
            comparison = json.loads((flow / "comparison/report.json").read_text())
            self.assertEqual(comparison["status"], "measured_gain", comparison)
            self.assertGreaterEqual(comparison["median_speed_ratio"], 1.10)
            self.assertEqual([op for op, _ in calls], ["experiment.run", "request"])
            self.assertEqual(calls[0][1]["source"], generated_source)
            self.assertEqual(calls[1][1]["params"]["source"], generated_source)
            self.assertFalse(installation.exists())
            self.assertFalse(state["permissions_granted_by_flow"])

            # This separate owner/admin action applies only to a disposable test
            # installation. Neither synthesis nor codeflow can grant it.
            def admin(op, params=None):
                return service.handle(
                    0,
                    {"v": 1, "id": uuid.uuid4().hex, "op": op, "params": params or {}},
                )

            with patch.object(service, "healthy", return_value={"integrity": True}):
                session = admin("admin.open")["session"]
                pending = admin("admin.pending", {"session": session})
                request = next(
                    item for item in pending if item["id"] == state["request"]
                )
                code = admin(
                    "admin.challenge", {"session": session, "request": request["id"]}
                )["code"]
                receipt = admin(
                    "admin.confirm",
                    {
                        "session": session,
                        "request": request["id"],
                        "code": code,
                        "digest": request["digest"],
                    },
                )
                self.assertEqual(
                    advance(flow, "test-usd", transport)["status"],
                    "awaiting_admin_apply",
                )
                apply_receipt(
                    receipt,
                    config=config,
                    installation=installation,
                    admin_state=self.root / "admin",
                    key_path=service.root / "usd/approval.key",
                    require_root=False,
                    service_stopper=lambda: None,
                )
                filename = calls[1][1]["params"]["filename"]
                self.assertEqual(
                    (installation / "extensions" / filename).read_text(),
                    generated_source,
                )
                # Production reads a root-owned journal; this unprivileged fixture
                # records the real, just-completed temporary administrative apply.
                service.approvals.finish(request["id"], "angewendet")
                self.assertEqual(
                    advance(flow, "test-usd", transport)["status"], "applied"
                )
                executed = transport(
                    "test-usd",
                    "extension.run",
                    {"filename": filename, "input": [-19001, 23]},
                )
                self.assertEqual(executed["output"], -18978)
                self.assertIn("Sandbox", executed["execution"])
        finally:
            service.approvals.db.close()

    def test_wrong_baseline_stops_without_claim_or_proposal(self):
        self.baseline.write_text("def solve(x): return 888\n")
        result = self.run_search()
        self.assertEqual(result["status"], "baseline_rejected")
        self.assertIsNone(result["proposal_id"])
        self.assertIsNone(result["selected"])
        self.assertEqual(result["candidates"], [])
        self.assertFalse(result["code_applied"])

    def test_unsolved_grammar_records_failures_without_silent_fallback(self):
        self.baseline.write_text("def solve(x): return x[0] ^ x[1]\n")
        self.training.write_text(
            json.dumps(
                suite(
                    [[2, 7], [8, 9], [4, 5], [3, 3], [11, 5], [13, 9]],
                    lambda x: x[0] ^ x[1],
                    "XOR is deliberately outside this expression grammar",
                )
            )
        )
        result = self.run_search()
        self.assertEqual(result["status"], "no_correct_candidate", result)
        self.assertIsNone(result["proposal_id"])
        self.assertEqual(len(result["candidates"]), 12)
        self.assertTrue(
            all(row["status"] == "incorrect" for row in result["candidates"])
        )

    def test_source_cannot_read_owner_files_in_sandbox(self):
        secret = self.root / "owner-secret.txt"
        secret.write_text("owner-private")
        self.baseline.write_text(
            f"def solve(x):\n    open({str(secret)!r}).read()\n    return sum(x)\n"
        )
        result = self.run_search()
        self.assertEqual(result["status"], "execution_failed", result)
        self.assertIn("Solver failed inside sandbox", result["error"])
        self.assertIsNone(result["proposal_id"])

    def test_prior_outcomes_are_bound_and_modified_source_is_rejected(self):
        first = self.run_search(max_candidates=2)
        second = self.run_search("second", prior=self.root / "search", max_candidates=2)
        self.assertEqual(second["prior_selection_sha256"], first["selection_sha256"])
        self.assertNotEqual(
            second["candidates"][0]["family"], first["candidates"][0]["family"]
        )
        path = self.root / "search" / first["selected"]["file"]
        path.chmod(0o600)
        path.write_text("def solve(x): return None\n")
        with self.assertRaisesRegex(ValueError, "source evidence changed"):
            self.run_search("third", prior=self.root / "search")
        self.assertFalse((self.root / "third").exists())

    def test_bounded_inputs_and_existing_output_are_not_overwritten(self):
        with self.assertRaisesRegex(ValueError, "Candidate budget"):
            self.run_search(max_candidates=1000)
        self.run_search(max_candidates=1)
        with self.assertRaises(FileExistsError):
            self.run_search(max_candidates=1)
        self.training.write_text(
            json.dumps(
                suite(
                    [list(range(33 + n)) for n in range(6)],
                    sum,
                    "Oversized input",
                )
            )
        )
        with self.assertRaisesRegex(ValueError, "bounded nonempty list"):
            self.run_search("oversized")


if __name__ == "__main__":
    unittest.main()

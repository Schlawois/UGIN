import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ugin.common import Denied
from ugin.researchlab import ResearchLab, run_candidate, validate_suite


class ResearchLabTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.lab = ResearchLab(self.root / "lab")
        self.proposal = {
            "field": "Eigene Untersuchung alternierender Summen",
            "hypothesis": "A positional alternating sum can be checked against paired sums.",
            "solver": "def solve(x):\n    return sum(v if i % 2 == 0 else -v for i,v in enumerate(x))",
            "verifier": "def verify(x, answer):\n    return type(answer) is int and answer == sum(x[::2]) - sum(x[1::2])",
        }
        values = [[1], [7], [1, 2], [3, -4], [1, 2, 3], [-9, 4, 2]]
        expected = [1, 7, -1, 7, 2, -11]
        self.suite = {
            "provenance": "Hand calculated external fixture; no claim of model discovery",
            "cases": [
                {"family": str(len(x)), "input": x, "expected": y, "wrong": [y + 1]}
                for x, y in zip(values, expected)
            ],
        }
        self.reference = self.root / "private-reference.json"
        self.reference.write_text(json.dumps(self.suite))

    def tearDown(self):
        self.temp.cleanup()

    def submit(self):
        return self.lab.submit(self.proposal, {"kind": "test_fixture"})

    def test_real_sandbox_solver_and_verifier_against_separate_labels(self):
        identifier = self.submit()
        result = self.lab.evaluate(identifier, self.reference)
        self.assertEqual(result["status"], "supported_on_reference", result)
        self.assertEqual(result["solver_correct"], 6)
        self.assertFalse(result["permissions_changed"])
        restored = ResearchLab(self.root / "lab")
        self.assertEqual(
            restored.evaluate(identifier, self.reference)["status"],
            "supported_on_reference",
        )
        self.assertEqual(
            len(list((self.root / "lab" / identifier).glob("review-*"))), 2
        )

    def test_always_accepting_verifier_fails_even_with_correct_solver(self):
        self.proposal["verifier"] = "def verify(x, answer):\n    return True"
        result = self.lab.evaluate(self.submit(), self.reference)
        self.assertEqual(result["status"], "rejected_on_reference")
        self.assertEqual(result["verifier_false_positive"], 6)
        self.assertEqual(result["solver_correct"], 6)

    def test_wrong_solver_is_not_saved_by_its_own_verifier(self):
        self.proposal["solver"] = "def solve(x):\n    return 0"
        self.proposal["verifier"] = "def verify(x, answer):\n    return answer == 0"
        result = self.lab.evaluate(self.submit(), self.reference)
        self.assertEqual(result["solver_correct"], 0)
        self.assertEqual(result["status"], "rejected_on_reference")
        self.assertEqual(result["verifier_false_negative"], 6)

    def test_host_file_is_not_visible_and_no_host_fallback(self):
        self.proposal["solver"] = (
            f"def solve(x):\n    return open({str(self.reference)!r}).read()"
        )
        result = self.lab.evaluate(self.submit(), self.reference)
        self.assertEqual(result["status"], "failed")
        self.assertIn("Candidate failed inside sandbox", result["error"])
        with patch("ugin.researchlab.sandbox_python", side_effect=Denied("no sandbox")):
            with self.assertRaises(Denied):
                run_candidate("def solve(x): return x", "solve", [1])

    def test_reference_answers_never_enter_solver_source(self):
        self.suite["cases"][0]["expected"] = "private-answer-canary-8572"
        self.reference.write_text(json.dumps(self.suite))
        seen = []

        def capture(code, allowed, package_directory):
            seen.append(code)
            return {"returncode": 0, "stdout": "[0,0,0,0,0,0]", "stderr": ""}

        with patch("ugin.researchlab.sandbox_python", side_effect=capture):
            result = self.lab.evaluate(self.submit(), self.reference)
        self.assertNotIn("private-answer-canary-8572", seen[0])
        self.assertNotIn(str(self.reference), seen[0])
        self.assertEqual(
            result["status"], "failed"
        )  # Invalid verifier output is not accepted.

    def test_invalid_suites_and_unknown_proposals_rejected(self):
        self.suite["cases"][0]["wrong"] = [1]
        with self.assertRaisesRegex(ValueError, "equals"):
            validate_suite(self.suite)
        with self.assertRaises(ValueError):
            self.lab.evaluate("../private-reference", self.reference)
        with self.assertRaises(ValueError):
            self.lab.submit({"field": "empty shell"}, {})

    def test_non_boolean_verifier_and_nonfinite_answers_rejected(self):
        with self.assertRaisesRegex(ValueError, "booleans"):
            run_candidate("def verify(x, a): return 1", "verify", [[1, 1]])
        with self.assertRaises(ValueError):
            run_candidate("def solve(x): return float('nan')", "solve", [1])

    def test_dynamic_proposal_queue_records_memory_without_reusing_reference(self):
        from ugin.knowledge import Knowledge
        from ugin.store import Store

        first = self.submit()
        self.proposal["field"] = "Noch nicht im festen Fächerkatalog"
        second = self.submit()
        reports = self.lab.run_pending(self.reference, budget=2)
        self.assertEqual({r["proposal_id"] for r in reports}, {first, second})
        self.assertEqual(self.lab.run_pending(self.reference, budget=2), [])
        store = Store(self.lab.root / "research-memory.sqlite")
        try:
            claims = Knowledge(store).lookup("Forschungsvorschlag " + first)["claims"]
            self.assertEqual(len(claims), 1)
            self.assertIn("supported_on_reference", claims[0]["value"])
        finally:
            store.db.close()

    def test_package_and_runtime_reference_paths_are_not_exposed(self):
        self.assertEqual(
            run_candidate(
                "def solve(x):\n    import os\n    return os.listdir('/app/ugin')",
                "solve",
                [1],
            ),
            [[]],
        )
        with self.assertRaisesRegex(ValueError, "runtime mounts"):
            ResearchLab("/usr/local/unsafe-lab")
        with self.assertRaisesRegex(ValueError, "runtime mounts"):
            self.lab.evaluate(self.submit(), "/usr/local/unsafe-reference.json")

    def test_always_rejecting_verifier_fails_positive_controls(self):
        self.proposal["verifier"] = "def verify(x, answer):\n    return False"
        result = self.lab.evaluate(self.submit(), self.reference)
        self.assertEqual(result["status"], "rejected_on_reference")
        self.assertEqual(result["verifier_false_negative"], 6)

    def test_generated_solver_cannot_fork_around_process_resource_limits(self):
        source = """def solve(x):
    import os
    try:
        pid = os.fork()
    except OSError as exc:
        return exc.errno
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
    return 0
"""
        self.assertEqual(run_candidate(source, "solve", [1]), [1])

    def test_generated_solver_gets_no_sockets_or_namespaces(self):
        source = """def solve(x):
    import ctypes, errno, os, socket
    found = []
    try:
        socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 12)
    except OSError as exc:
        found.append(exc.errno)
    try:
        os.unshare(os.CLONE_NEWUSER)
    except OSError as exc:
        found.append(exc.errno)
    found.append(ctypes.CDLL(None, use_errno=True).syscall(425, 1, 0) == -1)
    return found == [errno.EPERM, errno.EPERM, True]
"""
        self.assertEqual(run_candidate(source, "solve", [1]), [True])

    def test_future_annotations_remain_supported_after_process_filter(self):
        self.assertEqual(
            run_candidate(
                "from __future__ import annotations\ndef solve(x: MissingType):\n    return x+1",
                "solve",
                [2],
            ),
            [3],
        )
        with self.assertRaises(Denied):
            run_candidate(
                "from __future__ import annotations; import os\ndef solve(x): return 1",
                "solve",
                [2],
            )


if __name__ == "__main__":
    unittest.main()

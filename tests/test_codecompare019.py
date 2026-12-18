import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ugin.codecompare import _timing, compare
from ugin.common import Denied


class CodeComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.baseline = self.root / "baseline.py"
        self.candidate = self.root / "candidate.py"
        self.suite = self.root / "private-suite.json"
        self.output = self.root / "comparison"
        self.baseline.write_text(
            "def solve(x):\n    result = 0\n"
            "    for number in range(x):\n        result += number\n"
            "    return result\n"
        )
        self.candidate.write_text("def solve(x):\n    return x*(x-1)//2\n")
        self.reference = {
            "provenance": "Externally calculated test cases; fixture, not model discovery",
            "cases": [
                {
                    "family": str(n % 3),
                    "input": n * 100000,
                    "expected": (n * 100000) * (n * 100000 - 1) // 2,
                }
                for n in range(1, 7)
            ],
        }
        self.suite.write_text(json.dumps(self.reference))

    def tearDown(self):
        self.temp.cleanup()

    def compare(self, **kwargs):
        return compare(self.baseline, self.candidate, self.suite, self.output, **kwargs)

    def test_real_isolated_comparison_records_correctness_measurements_and_sources(
        self,
    ):
        original = self.baseline.read_bytes()
        report = self.compare()
        self.assertTrue(report["correctness_passed"], report)
        self.assertEqual(len(report["trials"]), 6)
        self.assertFalse(report["permissions_changed"])
        self.assertFalse(report["code_applied"])
        self.assertEqual(
            report["baseline_sha256"], hashlib.sha256(original).hexdigest()
        )
        self.assertEqual(self.baseline.read_bytes(), original)
        self.assertEqual((self.output / "baseline.py").read_bytes(), original)
        self.assertEqual(json.loads((self.output / "report.json").read_text()), report)
        times = {
            kind: [
                trial["elapsed_seconds"]
                for trial in report["trials"]
                if trial["source"] == kind
            ]
            for kind in ("baseline", "candidate")
        }
        self.assertTrue(all(t > 0 for values in times.values() for t in values))
        observed = _timing(times["baseline"], times["candidate"], True)
        self.assertEqual(report["passed"], observed["speed_gain_observed"])
        self.assertEqual(report["median_speed_ratio"], observed["median_speed_ratio"])

    def test_wrong_candidate_cannot_earn_a_speed_gain(self):
        self.candidate.write_text("def solve(x):\n    return 0\n")
        report = self.compare()
        self.assertEqual(report["status"], "candidate_rejected")
        self.assertFalse(report["correctness_passed"])
        self.assertFalse(report["passed"])
        self.assertFalse(report["speed_gain_observed"])
        self.assertEqual(report["trials"][-1]["failed_cases"], list(range(6)))

    def test_wrong_reference_is_reported_instead_of_defining_correctness(self):
        self.baseline.write_text("def solve(x):\n    return -1\n")
        report = self.compare()
        self.assertEqual(report["status"], "reference_rejected")
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["trials"]), 1)

    def test_reference_file_is_inaccessible_and_missing_sandbox_has_no_fallback(self):
        self.candidate.write_text(
            f"def solve(x):\n    return open({str(self.suite)!r}).read()\n"
        )
        report = self.compare()
        self.assertEqual(report["status"], "execution_failed")
        self.assertIn("FileNotFoundError", report["error"])
        self.assertFalse(report["passed"])
        self.output = self.root / "unavailable"
        with patch(
            "ugin.codecompare.sandbox_python", side_effect=Denied("unavailable")
        ):
            report = self.compare()
        self.assertEqual(report["status"], "execution_failed")
        self.assertIn("unavailable", report["error"])

    def test_hidden_labels_are_excluded_and_identical_sources_never_claim_gain(self):
        canary = "secret-label-269174"
        self.reference["cases"][0]["expected"] = canary
        self.suite.write_text(json.dumps(self.reference))
        self.candidate.write_bytes(self.baseline.read_bytes())
        seen = []
        answers = [[case["expected"] for case in self.reference["cases"]]]

        def capture(code, allowed, package_directory):
            seen.append(code)
            self.assertEqual(list(package_directory.iterdir()), [])
            return {"returncode": 0, "stdout": json.dumps(answers), "stderr": ""}

        with patch("ugin.codecompare.sandbox_python", side_effect=capture):
            report = self.compare()
        self.assertTrue(report["correctness_passed"])
        self.assertFalse(report["passed"])
        self.assertFalse(report["speed_gain_observed"])
        self.assertEqual(len(seen), 6)
        for code in seen:
            self.assertNotIn(canary, code)
            self.assertNotIn(str(self.suite), code)

    def test_gain_requires_actual_nonoverlapping_measurements_and_bounds(self):
        self.assertFalse(_timing([3, 4, 5], [1, 2, 3.5], True)["speed_gain_observed"])
        self.assertFalse(_timing([3, 4, 5], [1, 1, 1], False)["speed_gain_observed"])
        self.assertTrue(_timing([3, 4, 5], [1, 1, 1], True)["speed_gain_observed"])
        with self.assertRaises(ValueError):
            self.compare(repetitions=2)
        with self.assertRaises(ValueError):
            self.compare(iterations=33)
        self.compare()
        with self.assertRaises(FileExistsError):
            self.compare()


if __name__ == "__main__":
    unittest.main()

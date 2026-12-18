"""Acceptance scenarios (master prompt §15) that were only partly covered.

Scenario numbers refer to docs/SZENARIEN-021.md. Sources are synthetic or
simulated failures; no live network is used.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ugin import selfimprove as si
from ugin.app import App


class ChatScenarioTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.app = App(Path(self.temp.name))
        self.app.learner.sensor = lambda: 45  # simulated sensor

    def tearDown(self):
        self.app.close()
        self.temp.cleanup()

    def clean(self, answer):
        for raw in ("Traceback", "OSError", "ValueError", "unreachable", "Format kaputt"):
            self.assertNotIn(raw, answer)

    def test_2_explanation_connects_calculator_and_language(self):
        answer = self.app.chat.answer("15 × 27 erklären")
        self.assertIn("405", answer)
        self.assertIn("15 × 20", answer)  # the decomposition, not only the result

    def test_6_offline_gives_an_understandable_answer(self):
        with patch.object(self.app.chat, "reader",
                          side_effect=OSError("Network is unreachable")):
            answer = self.app.chat.answer("Wer ist Bundeskanzler?")
        self.assertIn("fehlendes Internet", answer)
        self.clean(answer)
        self.assertIn("= 2", self.app.chat.answer("1+1"))

    def test_22_broken_source_resumes_safely_without_raw_error(self):
        with patch.object(self.app.chat, "reader",
                          side_effect=ValueError("Format kaputt")):
            answer = self.app.chat.answer("Quelle: https://kaputt.invalid/ | Elektromotor")
        self.clean(answer)
        self.assertIn("Keine passende gelesene Quelle", answer)
        self.assertIn("= 2", self.app.chat.answer("1+1"))
        self.assertNotEqual(self.app.learner.state, "error")
        self.app.learner.run(cycles=1, epochs=5)  # the next learning cycle is reached
        self.assertEqual(self.app.learner.cycle, 1)


class WeakMathTests(unittest.TestCase):
    def test_18_weak_math_measurement_gives_a_reasoned_math_proposal(self):
        def run(seed):
            return {
                "curve": [3.0 - i * 0.001 for i in range(200)], "clipped_fraction": 0.1,
                "evaluations": {"validation": {
                    "nll": 2.0 + seed * 1e-3, "exact": 3, "examples": 30,
                    "domains": {"Mathematik": {"nll": 3.1, "exact": 0, "examples": 10},
                                "Logik": {"nll": 1.6, "exact": 2, "examples": 10},
                                "Sprache": {"nll": 1.4, "exact": 1, "examples": 10}},
                }},
            }

        results = [run(s) for s in (1, 2)]
        diagnosis = si.diagnose(results, si.summarize(results, "validation"))
        self.assertEqual(diagnosis["weakest_domain"], "Mathematik")
        proposals = si.propose(diagnosis, si.DEFAULT_PROCEDURE, [], limit=8)
        focus = [p for p in proposals if p["kind"] == "focus"]
        self.assertEqual(len(focus), 1)
        self.assertEqual(focus[0]["procedure"]["training"]["focus_domain"], "Mathematik")
        self.assertIn("highest validation NLL 3.100", focus[0]["rationale"])
        self.assertIn("Mathematik", focus[0]["prediction"])


if __name__ == "__main__":
    unittest.main()

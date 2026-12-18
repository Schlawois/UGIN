import json
import tempfile
import unittest
from pathlib import Path

from ugin import topics

ALL = {"Mathematik", "Statistik", "Sprache", "Psychologie", "Logik", "Physik"}


def metrics(**ratios):
    """Validation domain map: name -> exact ratio over 10 examples."""
    return {
        d: {"nll": 1.0 - r, "exact": round(10 * r), "examples": 10}
        for d, r in ratios.items()
    }


class TopicTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.n = 0

    def tearDown(self):
        self.tmp.cleanup()

    def round(self, train=ALL, report=None, **ratios):
        focus, reason = topics.next_focus(
            self.home, {"rounds": [0] * self.n}, report, train
        )
        self.n += 1
        record = {"focus_domain": focus, "report_sha256": f"r{self.n}"}
        topics.observe(self.home, record, metrics(**ratios))
        return focus, reason

    def test_default_graph_topological_deepest_first(self):
        graph = topics.prerequisites(self.home)
        self.assertEqual(
            topics.order(graph, "Psychologie"), ["Mathematik", "Statistik", "Sprache"]
        )
        self.assertEqual(topics.order(graph, "Biologie"), ["Mathematik", "Physik", "Chemie"])
        self.assertEqual(topics.order(graph, "Mathematik"), [])

    def test_cycles_and_bad_names_rejected_without_writing(self):
        with self.assertRaisesRegex(ValueError, "Zyklus"):
            topics.wish(self.home, "Mathematik", ["Psychologie"])
        with self.assertRaises(ValueError):
            topics.wish(self.home, "A", ["A"])
        for bad in ("", " X", "a\nb", "x" * 81, "ä" * 51, "a‮b"):
            with self.assertRaises(ValueError):
                topics.wish(self.home, bad)
        self.assertFalse((self.home / "topics.json").exists())
        # Removing an override must not restore a default entry that closes a cycle.
        topics.wish(self.home, "Statistik", [])
        topics.wish(self.home, "Mathematik", ["Statistik"])
        raw = (self.home / "topics.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "Zyklus"):
            topics.remove(self.home, "statistik")
        self.assertEqual(raw, (self.home / "topics.json").read_bytes())

    def test_wish_idempotent_override_and_remove(self):
        topics.wish(self.home, "Psychologie")
        first = (self.home / "topics.json").read_bytes()
        topics.wish(self.home, "Psychologie")
        self.assertEqual(first, (self.home / "topics.json").read_bytes())
        status = topics.wish(self.home, "Psychologie", ["Logik"])
        self.assertEqual(len(status["wishes"]), 1)
        self.assertEqual(status["prerequisites"]["Psychologie"], ["Logik"])
        self.assertEqual(status["wishes"][0]["status"], "active")
        status = topics.remove(self.home, "Psychologie")
        self.assertEqual(status["wishes"], [])
        self.assertEqual(status["prerequisites"]["Psychologie"], ["Statistik", "Sprache"])

    def test_interleave_cadence_and_threshold_streak(self):
        topics.wish(self.home, "Psychologie")
        good = dict(Mathematik=0.9, Sprache=0.9)
        # Statistik stays weak: P, P, W, P, P, W ...; Mathematik/Sprache mastered after 2.
        seen = [self.round(Statistik=0.1, Psychologie=0.0, **good)[0] for _ in range(8)]
        self.assertEqual(
            seen,
            ["Mathematik", "Mathematik", "Psychologie", "Statistik", "Statistik",
             "Psychologie", "Statistik", "Statistik"],
        )
        # One round at threshold, then a miss: the streak resets.
        self.round(Statistik=0.8, **good)
        self.round(Statistik=0.7, **good)
        self.assertEqual(topics.status(self.home)["progress"]["Statistik"]["streak"], 0)
        # Too few examples never count, even with a perfect ratio.
        topics.observe(self.home, {"focus_domain": None, "report_sha256": "few"},
                       {"Statistik": {"nll": 0.1, "exact": 3, "examples": 3}})
        self.assertEqual(topics.status(self.home)["progress"]["Statistik"]["streak"], 0)
        self.round(Statistik=0.8, **good)
        self.round(Statistik=0.9, **good)
        focus, reason = self.round(Statistik=0.9, Psychologie=0.9, **good)
        self.assertEqual((focus, reason), ("Psychologie", "Lernwunsch Psychologie"))
        self.round(Statistik=0.9, Psychologie=0.9, **good)
        status = topics.status(self.home)
        self.assertEqual(status["wishes"][0]["status"], "mastered")
        self.assertTrue(all(p["mastered"] for p in status["wishes"][0]["prerequisites"]))

    def test_prerequisite_reason_names_the_wish(self):
        topics.wish(self.home, "Psychologie")
        topics.observe(self.home, {"report_sha256": "a"}, metrics(Mathematik=1.0))
        topics.observe(self.home, {"report_sha256": "b"}, metrics(Mathematik=1.0))
        focus, reason = topics.next_focus(self.home, {}, None, ALL)
        self.assertEqual(focus, "Statistik")
        self.assertEqual(reason, "Voraussetzung für Psychologie: Statistik unter Schwelle")

    def test_unavailable_prerequisites_are_skipped_never_block(self):
        topics.wish(self.home, "Psychologie")
        focus, reason = topics.next_focus(self.home, {}, None, {"Psychologie", "Sprache"})
        self.assertEqual(focus, "Sprache")
        self.assertIn("übersprungen: Mathematik, Statistik", reason)
        focus, _ = topics.next_focus(self.home, {}, None, {"Psychologie"})
        self.assertEqual(focus, "Psychologie")
        # Wish without any data: next wish, then fallback restricted to train domains.
        topics.wish(self.home, "Logik")
        focus, reason = topics.next_focus(self.home, {}, None, {"Logik"})
        self.assertEqual(focus, "Logik")
        report = {"candidate": {"domains": metrics(Physik=0.1, Sprache=0.5, Chemie=0.0)}}
        focus, reason = topics.next_focus(self.home, {}, report, {"Physik"})
        self.assertEqual(focus, "Physik")
        self.assertIn("höchste Validierungs-NLL", reason)
        self.assertIn("Psychologie", reason)

    def test_fallback_without_wishes(self):
        report = {"candidate": {"domains": metrics(Logik=0.9, Physik=0.2, Chemie=0.0)}}
        self.assertEqual(topics.next_focus(self.home, {}, report, ALL)[0], "Physik")
        self.assertEqual(topics.next_focus(self.home, {}, None, ALL)[0], None)
        self.assertEqual(topics.next_focus(self.home, {}, report, set())[0], None)

    def test_restart_safe_deterministic_and_idempotent_observe(self):
        topics.wish(self.home, "Psychologie")
        first = topics.next_focus(self.home, {"rounds": []}, None, ALL)
        raw = (self.home / "topics.json").read_bytes()
        self.assertEqual(first, topics.next_focus(self.home, {"rounds": []}, None, ALL))
        self.assertEqual(raw, (self.home / "topics.json").read_bytes())
        record = {"focus_domain": first[0], "report_sha256": "same"}
        topics.observe(self.home, record, metrics(Mathematik=1.0))
        again = topics.observe(self.home, record, metrics(Mathematik=1.0))
        self.assertTrue(again["repeated"])
        state = json.loads((self.home / "topics.json").read_text())
        self.assertEqual(state["progress"]["Mathematik"]["streak"], 1)
        self.assertEqual(state["schedule"]["prerequisite_rounds"], 1)
        (self.home / "topics.json").write_text('{"schema": 1}')
        with self.assertRaises(ValueError):
            topics.status(self.home)

    def test_validation_only(self):
        report = {"validation": {"domains": metrics(Logik=0.9)},
                  "sealed": {"domains": metrics(Logik=0.0, Physik=1.0)}}
        topics.observe(self.home, {"report_sha256": "v"}, report)
        progress = topics.status(self.home)["progress"]
        self.assertEqual(set(progress), {"Logik"})
        self.assertEqual(progress["Logik"]["streak"], 1)
        with self.assertRaisesRegex(ValueError, "Validierung"):
            topics.observe(self.home, {"report_sha256": "s"},
                           {"sealed": {"domains": metrics(Logik=1.0)}})
        nested = {"candidate": {"domains": metrics(Logik=0.9)}}
        topics.observe(self.home, {"report_sha256": "c"}, nested)
        self.assertEqual(topics.status(self.home)["progress"]["Logik"]["streak"], 2)

    def test_case_variants_use_the_stored_spelling(self):
        topics.wish(self.home, "Psychologie")
        status = topics.wish(self.home, "psychologie", ["Logik"])
        self.assertEqual([w["name"] for w in status["wishes"]], ["Psychologie"])
        self.assertEqual(status["prerequisites"]["Psychologie"], ["Logik"])
        self.assertNotIn("psychologie", status["prerequisites"])
        self.assertEqual(topics.next_focus(self.home, {}, None, ALL)[0], "Logik")
        status = topics.remove(self.home, "PSYCHOLOGIE")
        self.assertEqual(status["wishes"], [])
        self.assertEqual(status["prerequisites"]["Psychologie"], ["Statistik", "Sprache"])
        # A new wish takes the default graph's spelling, so its prerequisites apply.
        status = topics.wish(self.home, "statistik")
        self.assertEqual(status["wishes"][0]["name"], "Statistik")
        self.assertEqual([p["name"] for p in status["wishes"][0]["prerequisites"]],
                         ["Mathematik"])

    def test_malformed_inputs_never_raise_out_of_scheduling(self):
        for report in ({"candidate": {"domains": [1]}}, {"candidate": [1]}, [1], "x",
                       {"candidate": {"domains": {"Logik": [1], "Physik": {"nll": "a"}}}}):
            self.assertEqual(topics.next_focus(self.home, {}, report, ALL),
                             (None, "Kein Schwerpunkt: keine verwertbare frühere Prüfung"))
        out = topics.observe(self.home, {"report_sha256": "neg"},
                             {"Logik": {"exact": 0, "examples": -1, "nll": 1.0},
                              "Physik": {"exact": 9, "examples": 10, "nll": 0.1}})
        self.assertEqual(set(out["progress"]), {"Physik"})


if __name__ == "__main__":
    unittest.main()

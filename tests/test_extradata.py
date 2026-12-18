import json
import re
import statistics
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path

from ugin import extradata
from ugin.common import digest
from ugin.modeldata import prepare, prompt, split_for
from ugin.studydata import rows as study_rows

PINNED = {  # level-0 (family, answer) digests; a change re-splits trained data
    "Statistik": "6661d6837f915a0c7bf59b9240a2b70e0a313fa78772179ea30726cfb111e18c",
    "Wahrscheinlichkeit": "5e0ffb472e5f9b726ca94ae7a0c954d7def8cc6e50e8dabfec530f957fc6fcaa",
}


def fraction(text):
    return Fraction(text)


class ExtraDataTests(unittest.TestCase):
    def test_available_and_bounds(self):
        self.assertTrue(extradata.available("Statistik"))
        self.assertFalse(extradata.available("Psychologie"))
        with self.assertRaises(ValueError):
            extradata.rows("Psychologie", 0)
        for level in (-1, 9, "0", True):
            with self.assertRaises(ValueError):
                extradata.rows("Statistik", level)

    def test_statistik_answers_are_exact_and_reduced(self):
        for row in extradata.rows("Statistik", 8):
            kind, values = row["family"].split(":", 1)
            values = json.loads(values)
            self.assertIn(json.dumps(values), row["question"])
            expected = {
                "statistik-mean": lambda v: statistics.mean(map(Fraction, v)),
                "statistik-median": lambda v: statistics.median(map(Fraction, v)),
                "statistik-range": lambda v: max(v) - min(v),
                "statistik-mode": lambda v: statistics.mode(v),
            }[kind](values)
            self.assertEqual(fraction(row["answer"]), expected, row)
            self.assertEqual(row["answer"], str(Fraction(expected)))
            if kind == "statistik-mode":
                counts = Counter(values).most_common(2)
                self.assertTrue(len(counts) == 1 or counts[0][1] > counts[1][1])

    def test_wahrscheinlichkeit_answers_are_exact(self):
        for row in extradata.rows("Wahrscheinlichkeit", 8):
            parts = row["family"].split(":")
            kind, args = parts[0], parts[1:]
            if kind == "wahrscheinlichkeit-augensumme":
                outcomes = [a + b for a, b in product(range(1, 7), repeat=2)]
                expected = Fraction(outcomes.count(int(args[0])), 36)
            elif kind == "wahrscheinlichkeit-muenzen":
                flips = list(product((0, 1), repeat=int(args[0])))
                expected = Fraction(sum(sum(f) == int(args[1]) for f in flips), len(flips))
            elif kind == "wahrscheinlichkeit-urne":
                expected = Fraction(int(args[0]), int(args[0]) + int(args[1]))
            else:
                self.assertEqual(kind, "wahrscheinlichkeit-wuerfel")
                self.assertTrue(1 <= len(args[0]) <= 5)
                expected = Fraction(len(args[0]), 6)
            self.assertEqual(row["answer"], str(expected), row)
            self.assertTrue(0 < expected < 1)

    def test_schema_sizes_uniqueness_and_split_coverage(self):
        for domain in extradata.GENERATORS:
            low, high = extradata.rows(domain, 0), extradata.rows(domain, 8)
            self.assertTrue(all(r in high for r in low))
            for row in high:
                self.assertEqual(
                    set(row), {"domain", "question", "answer", "family", "provenance", "license"}
                )
                self.assertEqual(row["domain"], domain)
                self.assertTrue(row["question"].startswith("[" + domain + "] "))
                self.assertLessEqual(
                    len(prompt(row["question"], domain).encode()) + len(row["answer"].encode()) + 1,
                    192,
                )
            keys = [re.sub(r"\s+", " ", r["question"].casefold()).strip() for r in high]
            self.assertEqual(len(keys), len(set(keys)))
            self.assertEqual(len({r["family"] for r in high}), len(high))
            self.assertEqual(
                {split_for(r["family"]) for r in low}, {"train", "validation", "sealed"}
            )

    def test_family_stability(self):
        for domain, pinned in PINNED.items():
            rows = extradata.rows(domain, 0)
            self.assertEqual(rows, extradata.rows(domain, 0))
            self.assertEqual(digest([(r["family"], r["answer"]) for r in rows]), pinned)

    def test_modeldata_accepts_with_studydata(self):
        rows = study_rows(0) + extradata.rows("Statistik", 0) + extradata.rows(
            "Wahrscheinlichkeit", 0
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.jsonl"
            source.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            # The model's context: planning rows need up to 256 bytes.
            counts = prepare(source, Path(tmp) / "data.sqlite", 256)
        self.assertEqual(sum(counts.values()), len(rows))


if __name__ == "__main__":
    unittest.main()

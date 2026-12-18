import importlib.util
import tempfile
import unittest
from pathlib import Path

from ugin.corpus import START_DOMAINS
from ugin.modeldata import ROUTING, Dataset, prepare, prompt, split_for
from ugin.verbund import PLANNING
from ugin.studydata import rows


class StudyDataTests(unittest.TestCase):
    def test_all_stages_are_exact_bounded_unique_and_transfer_families_stay_together(
        self,
    ):
        values = rows(8)
        questions = [r["question"].casefold().strip() for r in values]
        self.assertEqual(len(questions), len(set(questions)))
        # Planning rows need up to the model's 256 bytes; every other row 192.
        self.assertTrue(
            all(
                len(prompt(r["question"], r["domain"]).encode())
                + len(r["answer"].encode())
                + 1
                <= (256 if r["domain"] == PLANNING else 192)
                for r in values
            )
        )
        transfer = {}
        # Subject-recognition rows share the family of the question they quote.
        for row in (r for r in values if r["domain"] not in (ROUTING, PLANNING)):
            if row["family"].startswith("transfer-list-sum:"):
                transfer.setdefault(row["family"], []).append(row)
            if row["family"].startswith("bracket-language:"):
                word = row["family"].split(":", 1)[1]
                balance = 0
                valid = True
                for char in word:
                    balance += 1 if char == "(" else -1
                    valid &= balance >= 0
                valid &= balance == 0
                self.assertEqual(row["answer"], "ja" if valid else "nein")
        self.assertTrue(transfer)
        for group in transfer.values():
            self.assertEqual(
                {r["domain"] for r in group}, {"Mathematik", "Physik", "Programmierung"}
            )
            self.assertEqual(len({r["answer"] for r in group}), 1)
            self.assertEqual(len({split_for(r["family"]) for r in group}), 1)
        # Every subject task of level 0 stays; the subject-recognition sample
        # is drawn per level.
        first = {(r["question"], r["answer"], r["family"]) for r in rows(0)
                 if r["domain"] not in (ROUTING, PLANNING)}
        self.assertTrue(
            first.issubset({(r["question"], r["answer"], r["family"]) for r in values})
        )

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "Optional training dependency"
    )
    def test_fixed_stratified_validation_covers_all_domains_without_sealed_rows(self):
        import json
        from ugin.lessonworker import balanced_indices

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, data = root / "source.jsonl", root / "data.sqlite"
            source.write_text("".join(json.dumps(r) + "\n" for r in rows(1)
                                      if len((prompt(r["question"], r["domain"]) + r["answer"])
                                             .encode()) < 192))  # as round_data does
            prepare(source, data, 192)
            dataset = Dataset(data, "validation", 192)
            try:
                indices = balanced_indices(dataset, 48)
                self.assertEqual(indices, balanced_indices(dataset, 48))
                domains = {}
                for idx in indices:
                    row = dataset[idx][2]
                    self.assertEqual(split_for(row["family"]), "validation")
                    domains[row["domain"]] = domains.get(row["domain"], 0) + 1
                # Six subjects, subject recognition, and planning where it fits 192.
                self.assertEqual(set(domains) - {ROUTING, PLANNING}, set(START_DOMAINS))
                self.assertIn(ROUTING, domains)
                self.assertTrue(all(count >= 4 for count in domains.values()))
            finally:
                dataset.close()


if __name__ == "__main__":
    unittest.main()

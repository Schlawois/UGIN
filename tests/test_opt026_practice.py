"""Pass 3, R13 (owner decision 7, 23.11.2026): a recomposed copy practice
for planning, only as a test behind a switch that stays off. Off, every row
and the prepared data are the bytes of 022ed36."""

import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path

from ugin import studydata
from ugin.modeldata import file_digest, prepare, split_for
from ugin.verbund import PLANNING, fits

PRACTICE = "UGIN copy practice for planning, made-up words and numbers"


def sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def task_of(question):
    return question.split(" | ")[0].removeprefix("Aufgabe: ")


def two_digits(text):
    return any(len(run) >= 2 for run in re.findall(r"\d+", text))


class PracticeMixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.off = studydata.rows(0, context=256)
        cls.r13 = studydata.rows(0, context=256, practice_mix="r13")
        cls.practice = studydata._practice_rows("r13")

    def test_switch_is_off_by_default(self):
        self.assertEqual(studydata.PRACTICE_MIX, "17.11")
        self.assertEqual(self.off, studydata.rows(0, context=256, practice_mix="17.11"))
        self.assertIs(studydata._practice_rows("17.11"), studydata._practice())

    def test_off_data_is_bit_identical_to_before(self):
        # Computed on 022ed36, before R13.
        self.assertEqual(sha(self.off), "8484866f43fb340504aba113898f033787bba760013f628106d4243880f6d60a")
        self.assertEqual(sha(list(studydata._practice())),
                         "7ba1768f15b7ac57fa50d7a26c50b4d7b7102f6470f0f7ba83c080c7e569f0c8")
        self.assertEqual(sha(list(studydata._new_chains(1, 0))),
                         "6187bc60fcae755fc3fb02193834d9be0afbf5a722e28b55be7350dcac98c0dd")
        # Prepared as learningplan.round_data does: the data sha of the live rounds.
        with tempfile.TemporaryDirectory() as folder:
            source, data = Path(folder) / "source.jsonl", Path(folder) / "data.sqlite"
            source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self.off))
            prepare(source, data, 256)
            self.assertEqual(file_digest(data),
                             "4c9225b98d451de98c4d38588d459132454aa9888d7dc96bd2f2d26326c000ad")

    def test_unknown_mix_is_refused(self):
        with self.assertRaises(ValueError):
            studydata.rows(0, practice_mix="r14")
        with self.assertRaises(ValueError):
            studydata._practice_rows("r14")

    def test_r13_keeps_size_and_planning_share(self):
        self.assertEqual(len(self.practice), studydata.PRACTICE_CHAINS)
        self.assertEqual(studydata.R13_WORD_ROWS + studydata.R13_NUMBER_ROWS, studydata.PRACTICE_CHAINS)

        def train(rows, domain=None):
            return sum(1 for r in rows if split_for(r["family"]) == "train"
                       and (domain is None or r["domain"] == domain))

        self.assertEqual(train(self.r13, PLANNING), train(self.off, PLANNING))
        self.assertEqual(train(self.r13), train(self.off))
        self.assertEqual(len(self.r13), len(self.off))

    def test_r13_composition(self):
        steps = [int(re.search(r"\| Schritt (\d+),", q)[1]) for _, q, _ in self.practice]
        words = [a.rsplit(" ", 1)[1][:-1] for (_, _, a), step in zip(self.practice, steps)
                 if step == 1 and a.startswith("Sprache: ")]
        self.assertEqual(len(words), studydata.R13_WORD_ROWS)
        german = sum(bool(studydata.GERMAN_SPELLING.search(w.lower())) for w in words) / len(words)
        self.assertTrue(0.4 <= german <= 0.6, german)
        numbers = [(a.partition(": ")[0], step) for (_, _, a), step in zip(self.practice, steps)
                   if two_digits(a)]
        self.assertEqual(len(numbers), studydata.R13_NUMBER_ROWS)
        self.assertGreaterEqual(len({subject for subject, _ in numbers}), 3)
        self.assertGreaterEqual(sum(step > 1 for _, step in numbers), len(numbers) / 2)

    def test_r13_words(self):
        import random

        known = {w.casefold() for w in studydata.WORDS}
        words = [a.rsplit(" ", 1)[1][:-1] for f, _, a in self.practice if "-word:" in f]
        self.assertEqual(len(words), studydata.R13_WORD_ROWS)
        self.assertFalse({w.casefold() for w in words} & known)
        rng = random.Random(0)
        drawn = [studydata._practice_word(rng) for _ in range(4000)]
        german = 0
        for word in [*words, *drawn]:
            self.assertFalse(word.startswith(("ß", "Ss", "ss")), word)
            if studydata.GERMAN_SPELLING.search(word.lower()):
                german += 1
            else:  # a plain word is one of _made_up_word's: single consonants and vowels
                self.assertRegex(word.lower(), r"^(?:[bdfghklmnprstvwz][aeiou])+[nrstl]?$")
        self.assertTrue(0.4 <= german / len(words + drawn) <= 0.6)

    def test_r13_guards(self):
        families = [f for f, _, _ in self.practice]
        self.assertEqual({split_for(f) for f in families}, {"train"})
        questions = [q for _, q, _ in self.practice]
        self.assertEqual(len(set(questions)), len(questions))
        tasks = {task_of(q).casefold() for q in questions}
        self.assertEqual(len(tasks), len(questions))
        others = {task.casefold() for _, task, _ in (*studydata._chains(), *studydata._harder())}
        self.assertFalse(tasks & others)
        for family, question, answer in self.practice:
            self.assertTrue(fits(question, answer), family)
            if "-number:" in family:
                subject, asked = answer.split(": ", 1)
                if not (subject == "Sprache" and "| Schritt 1," in question):
                    self.assertIn(f"[{subject}] {asked}", studydata._known(), family)

    def test_r13_changes_train_only(self):
        def held(rows):
            return [r for r in rows if split_for(r["family"]) != "train"]

        self.assertEqual(held(self.r13), held(self.off))
        train = {json.dumps(r, sort_keys=True) for r in self.r13 if split_for(r["family"]) == "train"}
        before = {json.dumps(r, sort_keys=True) for r in self.off if split_for(r["family"]) == "train"}
        changed = [json.loads(r) for r in train ^ before]
        self.assertEqual(len(changed), 2 * studydata.PRACTICE_CHAINS)
        self.assertEqual({r["provenance"] for r in changed}, {PRACTICE})
        # The rows before the practice keep their order (and their idx after prepare).
        cut = next(i for i, r in enumerate(self.off) if r["provenance"] == PRACTICE)
        self.assertEqual(self.r13[:cut], self.off[:cut])

    def test_new_chains_follow_the_mix(self):
        self.assertEqual(studydata._new_chains(1, 0), studydata._new_chains(1, 0, "17.11"))
        new = {task for _, task, _ in studydata._new_chains(1, 0, "r13")}
        self.assertTrue(new)
        self.assertFalse(new & {task_of(q) for _, q, _ in self.practice})
        staged = studydata.rows(0, context=256, planning=(0, 1), practice_mix="r13")
        families = {r["family"] for r in staged}
        self.assertFalse({f for f in families if f.startswith("plan-practice:")})
        self.assertLessEqual({f for f, _, _ in self.practice}, families)


if __name__ == "__main__":
    unittest.main()

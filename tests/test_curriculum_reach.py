"""A perfect learner must be able to pass the lesson review at every level.

The oracle knows only the train split (memory) and rules it computes itself
from the question text; it never reads a held-out answer.
"""

import json
import re
import sqlite3
import statistics
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path

from ugin import extradata
from ugin.corpus import START_DOMAINS
from ugin.learningplan import GATE_MIN_EXAMPLES, review_limit
from ugin.modeldata import (
    RECALL_TYPES,
    ROUTING,
    ROUTING_QUESTION,
    Dataset,
    balanced_indices,
    family_type,
    prepare,
    reachable_types,
    review_gate,
    review_score,
    split_for,
    strata,
)
from ugin.studydata import curriculum_chains
from ugin.studydata import rows as study_rows
from ugin.verbund import PLANNING, planning_rows


def _ints(text):
    return [int(v) for v in re.findall(r"\d+", text)]


def _boolean(expression, **values):
    text = expression.replace("wahr", "True").replace("falsch", "False")
    for german, python in (("und", "and"), ("oder", "or"), ("nicht", "not")):
        text = re.sub(rf"\b{german}\b", python, text)
    return bool(eval(text, {"__builtins__": {}}, values))


def _steps(a, b):
    tens, ones = a // 10 * 10, a % 10
    parts = [(tens, b)] + ([(ones, b)] if ones else [])
    text = ", ".join(f"{x}*{y}={x * y}" for x, y in parts)
    return text + (f", {tens * b}+{ones * b}={a * b}" if ones else "")


_SUBJECTS: dict[str, str] = {}
_PLANS: dict[str, str] = {}


def solve(row):
    """Answer a held-out row from its question alone (None: no rule known)."""
    q = row["question"].split("] ", 1)[1]
    if row["domain"] == PLANNING:  # the next step of a fixed chain
        if not _PLANS:
            _PLANS.update((f"[{PLANNING}] {q}", a) for _, task, steps in curriculum_chains()
                          for q, a in planning_rows(task, steps))
        return _PLANS.get(row["question"])
    if row["domain"] == ROUTING:  # the subject of the question that is quoted
        if not _SUBJECTS:
            _SUBJECTS.update((r["question"].split("] ", 1)[1], r["domain"])
                             for r in study_rows(8) if r["domain"] not in (ROUTING, PLANNING))
            _SUBJECTS.update((task, PLANNING) for _, task, _ in curriculum_chains())
        return _SUBJECTS.get(q[len(ROUTING_QUESTION.format("")):])
    kind, domain = family_type(row["family"]), row["domain"]
    lists = [json.loads(m) for m in re.findall(r"\[[-\d, ]*\]", q)]
    word = (re.findall(r"Wort (\S+?)[ ?.]", q) + re.findall(r"in (\S+) vor\?", q)
            + re.findall(r"von (\S+)\?", q) + re.findall(r"len\('(.+)'\)", q) + [""])[0]
    if kind in ("add-table", "addition"):
        a, b = _ints(q)[-2:]
        return f"{a + b} m." if domain == "Physik" else str(a + b)
    if kind == "subtraction":
        a, b = _ints(q)
        return str(a - b)
    if kind in ("mul-table", "mul"):
        a, b = _ints(q)
        if q.startswith("Rechne schrittweise"):
            return _steps(a, b)
        if domain == "Physik":
            return f"{a * b} Wh." if "Energie" in q else f"{a * b} m."
        return str(a * b)
    if kind == "linear":
        a, c = _ints(q)
        return f"x={c - a}"
    if kind == "convert-km":
        return f"{1000 * _ints(q)[0]} m."
    if kind == "convert-min":
        return f"{60 * _ints(q)[0]} s."
    if kind == "logic":
        a, b = _ints(q)[:2]
        return str(int(bool(a and b)))
    if kind in ("bool-table", "boolean-chain"):
        return "wahr" if _boolean(q[len("Werte aus: "):-1]) else "falsch"
    if kind == "bool-expr":
        values = dict(re.findall(r"([ABC])=(\d)", q))
        expression = q.split("Was ist ", 1)[1][:-1]
        return str(int(_boolean(expression, **{k: v == "1" for k, v in values.items()})))
    if kind == "order":
        taller = set(re.findall(r"(\w+) ist \w+ als (\w+)\.", q))
        changed = True
        while changed:
            extra = {(a, d) for a, b in taller for c, d in taller if b == c} - taller
            changed, taller = bool(extra), taller | extra
        x, y = re.findall(r"Ist (\w+) \w+ als (\w+)\?", q)[0]
        return "ja" if (x, y) in taller else "nein"
    if kind == "transfer-list-sum":
        return str(sum(lists[0]))
    if kind == "constant-difference-test":
        values = lists[0]
        return "ja" if len({b - a for a, b in zip(values, values[1:])}) == 1 else "nein"
    if kind == "bracket-language":
        depth, ok = 0, True
        for char in q.split("Klammern ", 1)[1].split(" ", 1)[0]:
            depth += 1 if char == "(" else -1
            ok &= depth >= 0
        return "ja" if ok and depth == 0 else "nein"
    if kind == "sources":
        return str(len(set(q.split(": ", 1)[1].split(".", 1)[0].split(", "))))
    if kind == "replication":
        return str(q.split(": ", 1)[1].split(".", 1)[0].split(", ").count("ja"))
    if kind == "py-mod":
        a, b = _ints(q)
        return str(a % b)
    if kind == "py-max":
        return str(max(lists[0]))
    if kind == "py-index":
        return str(lists[0][int(q.rsplit("[", 1)[1].split("]")[0])])
    if kind == "word-length":
        return str(len(word))
    if kind == "reverse":
        return word[::-1]
    if kind == "letter-last":
        return word[-1]
    if kind == "letter-count":
        letter = re.findall(r"Buchstabe (\S) in", q)[0]
        return str(word.lower().count(letter))
    if kind == "letter-at":
        return word[int(_ints(q)[0]) - 1]
    if kind == "alpha-order":
        first, second = re.findall(r"zuerst: (\S+) oder (\S+)\?", q)[0]
        return min(first, second, key=str.lower)
    if kind.startswith("statistik-"):
        values = [Fraction(v) for v in lists[0]]
        rule = {"mean": statistics.mean, "median": statistics.median,
                "range": lambda v: max(v) - min(v),
                "mode": lambda v: Counter(v).most_common(1)[0][0]}[kind.split("-", 1)[1]]
        return str(Fraction(rule(values)))
    if kind == "wahrscheinlichkeit-urne":
        red, blue = _ints(q)[:2]
        return str(Fraction(red, red + blue))
    if kind == "wahrscheinlichkeit-wuerfel":
        return str(Fraction(len(_ints(q.split("{", 1)[1])), 6))
    return None


def _rows(db, split):
    return [
        dict(zip(("idx", "domain", "question", "answer", "family"), r))
        for r in db.execute(
            "SELECT idx,domain,question,answer,family FROM samples WHERE split=?", (split,)
        )
    ]


def _fact(row):
    """Order-free operand key of commutative facts (a+b ~ b+a, a*b ~ b*a)."""
    kind = family_type(row["family"])
    if kind in ("add-table", "addition"):
        return "sum", tuple(sorted(_ints(row["question"].split("] ", 1)[1])[-2:]))
    if kind in ("mul-table", "mul"):
        return "product", tuple(sorted(_ints(row["question"].split("] ", 1)[1])))
    return None


def _build(folder, name, values):
    source, data = Path(folder) / f"{name}.jsonl", Path(folder) / f"{name}.sqlite"
    source.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in values))
    prepare(source, data, 256)
    return data


def oracle_review(values, data):
    """Score a perfect learner (train memory plus computed rules) on the exact
    review selection; returns the strata layers and the failed (row, answer)s."""
    validation, training = Dataset(data, "validation", 256), Dataset(data, "train", 256)
    try:
        limit = review_limit(values)
        memory = {(r["domain"], r["question"]): r["answer"] for r in _rows(training.db, "train")}
        layers, wrong = {}, []
        for name, dataset, types in (("validation", validation, None),
                                     ("recall", training, RECALL_TYPES)):
            indices = balanced_indices(dataset, limit, types)
            assert indices == balanced_indices(dataset, limit, types)
            picked, failed = [], set()
            for index in indices:
                row = dataset[index][2]
                answer = memory.get((row["domain"], row["question"])) if types else solve(row)
                if answer != row["answer"]:
                    failed.add(index)
                    wrong.append((row, answer))
                picked.append((row["domain"], row["family"], index))
            reachable = reachable_types(validation.db) if types is None else None
            layers[name] = strata(picked, failed, reachable)
        kinds: dict[str, set] = {}
        for index in balanced_indices(validation, limit):
            row = validation[index][2]
            kinds.setdefault(row["domain"], set()).add(family_type(row["family"]))
        return layers, wrong, kinds
    finally:
        validation.close()
        training.close()


class CurriculumReachTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.levels = {}
        for level in range(9):
            values = study_rows(level)
            cls.levels[level] = (values, _build(cls.tmp.name, f"l{level}", values))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_data_is_large_deterministic_and_leak_free(self):
        self.assertEqual(study_rows(0), study_rows(0))
        for level, (values, data) in self.levels.items():
            with self.subTest(level=level):
                self.assertGreaterEqual(len(values), 10000)
                db = sqlite3.connect(data)
                by_split = {s: _rows(db, s) for s in ("train", "validation", "sealed")}
                db.close()
                families = {s: {r["family"] for r in v} for s, v in by_split.items()}
                self.assertFalse(families["train"] & (families["validation"] | families["sealed"]))
                self.assertFalse(families["validation"] & families["sealed"])
                facts = {s: {_fact(r) for r in v} - {None} for s, v in by_split.items()}
                self.assertFalse(facts["train"] & (facts["validation"] | facts["sealed"]))
                held = by_split["validation"] + by_split["sealed"]
                self.assertFalse([r for r in held if family_type(r["family"]) in RECALL_TYPES])
                for domain in START_DOMAINS:
                    self.assertGreaterEqual(
                        sum(r["domain"] == domain for r in by_split["train"]), 300, domain
                    )

    def test_finite_tables_are_taught_completely(self):
        values, _ = self.levels[0]
        taught = {(r["family"], r["question"]) for r in values if split_for(r["family"]) == "train"}
        for a in range(10):
            for b in range(10):
                self.assertIn((f"add-table:{min(a, b)}:{max(a, b)}", f"[Mathematik] Was ist {a}+{b}?"), taught)
        for a in range(1, 11):
            for b in range(1, 11):
                self.assertIn((f"mul-table:{min(a, b)}:{max(a, b)}", f"[Mathematik] Was ist {a}*{b}?"), taught)
        self.assertTrue(all(split_for(r["family"]) == "train" for r in values
                            if family_type(r["family"]) in RECALL_TYPES))
        self.assertTrue(any(family_type(r["family"]) == "concept" for r in values))

    def test_every_held_out_row_is_computable_from_its_question(self):
        for level, (_, data) in self.levels.items():
            db = sqlite3.connect(data)
            try:
                reachable = reachable_types(db)
                for split in ("validation", "sealed"):
                    for row in _rows(db, split):
                        self.assertIn(family_type(row["family"]), reachable, row)
                        self.assertEqual(solve(row), row["answer"], (level, row))
            finally:
                db.close()

    def test_perfect_learner_passes_the_review_gate_at_every_level(self):
        for level, (values, data) in self.levels.items():
            with self.subTest(level=level):
                layers, wrong, kinds = oracle_review(values, data)
                self.assertEqual(wrong, [])
                self.assertEqual(layers["validation"]["reachable_share"], 1.0)
                gate = review_gate({"strata": layers}, START_DOMAINS, GATE_MIN_EXAMPLES)
                self.assertTrue(gate["passed"], gate)
                # Every subject is reviewed over several kinds of task.
                self.assertTrue(all(len(k) >= 2 for d, k in kinds.items()
                                    if d not in (ROUTING, PLANNING)), kinds)

    def test_wish_practice_is_reachable_too(self):
        # Prerequisite subjects join the round data for open learning wishes.
        with tempfile.TemporaryDirectory() as tmp:
            for level in (0, 8):
                with self.subTest(level=level):
                    values = study_rows(level) + [
                        r for d in extradata.GENERATORS for r in extradata.rows(d, level)]
                    data = _build(tmp, f"wish{level}", values)
                    db = sqlite3.connect(data)
                    held = _rows(db, "validation") + _rows(db, "sealed")
                    reachable = reachable_types(db)
                    db.close()
                    for row in held:
                        self.assertIn(family_type(row["family"]), reachable, row)
                        self.assertEqual(solve(row), row["answer"], row)
                    layers, wrong, _ = oracle_review(values, data)
                    self.assertEqual(wrong, [])
                    domains = [*START_DOMAINS, *extradata.GENERATORS]
                    gate = review_gate({"strata": layers}, domains, GATE_MIN_EXAMPLES)
                    self.assertTrue(gate["passed"], gate)

    def test_gate_reads_reachable_items_and_recall_and_old_reports(self):
        layers = {
            "validation": strata(
                [("Sprache", "reverse:Haus", i) for i in range(8)]
                + [("Sprache", "concept:x", 99)], {99}, {"reverse"}),
            "recall": strata([("Sprache", "plural:Haus", 1), ("Sprache", "concept:x", 2)], {2}),
        }
        self.assertAlmostEqual(layers["validation"]["reachable_share"], 8 / 9)
        gate = review_gate({"strata": layers}, ["Sprache"])
        self.assertEqual(gate["domains"]["Sprache"]["reachable_exact"], 8)
        self.assertFalse(gate["passed"])  # recall 1/2 is below 0.8
        layers["recall"] = strata([("Sprache", "plural:Haus", 1)], set())
        self.assertTrue(review_gate({"strata": layers}, ["Sprache"])["passed"])
        self.assertFalse(review_gate({"strata": layers}, ["Sprache", "Logik"])["passed"])
        old = {"candidate": {"domains": {"Logik": {"examples": 8, "exact": 7}}}}
        self.assertTrue(review_gate(old, ["Logik"])["passed"])
        old["candidate"]["domains"]["Logik"]["exact"] = 6
        self.assertFalse(review_gate(old, ["Logik"])["passed"])
        self.assertFalse(review_gate(old, ["Physik"], min_examples=0)["passed"])
        # Candidate and baseline are scored on the same fixed selection.
        report = {
            "candidate": {"domains": {"Sprache": {}}},
            "baseline": {"domains": {"Sprache": {}}},
            "strata": layers,
            "baseline_strata": {"validation": strata(
                [("Sprache", "reverse:Haus", i) for i in range(8)], set(range(5)), {"reverse"})},
        }
        self.assertEqual(review_score(report), 9)
        self.assertEqual(review_score(report, "baseline"), 3)
        self.assertFalse(review_gate(report, ["Sprache"], side="baseline")["passed"])


if __name__ == "__main__":
    unittest.main()

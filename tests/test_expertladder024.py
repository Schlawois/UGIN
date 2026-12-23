"""Owner 23.11.2026 (4, changed): an expert that keeps failing is never
paused. After three rejected rounds on the same data its rounds climb a
ladder: new practice rows of the types its kept model fails plus more
steps, then the same from the core's live model, then from fresh weights,
then again. The review always compares with the expert's kept model."""

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from ugin import learningplan, metastudy, modeldata, studydata
from ugin.modeldata import family_type, file_digest, prepare, prompt, split_for

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch

    from ugin import lineage
    from ugin.modelbundle import export_bundle, load_bundle
    from ugin.modeltrain import load_checkpoint, train
    from ugin.modeltypes import build_model, configuration

TINY = {"width": 16, "layers": 1, "heads": 2, "context": 192, "expansion": 3,
        "checkpoint_blocks": False}
STEPS = 10
OWNER_DEFAULT = learningplan.PILOTS_RAN[1]
# The kept Physik model of 23.11.2026 (validation types of its review).
PHYSIK = {"addition": (6, 9), "convert-km": (8, 10), "convert-min": (2, 9), "mul": (4, 10),
          "transfer-list-sum": (0, 10)}
PHYSIK_WEAK = ["transfer-list-sum", "convert-min", "mul", "addition"]
COVERED = {
    "Physik": ["transfer-list-sum", "convert-min", "mul", "addition", "convert-km"],
    "Programmierung": ["py-index", "transfer-list-sum", "py-max", "mul", "py-mod", "addition"],
    "Mathematik": ["transfer-list-sum", "mul", "subtraction", "linear", "addition"],
    "Forschung": ["sources"],
}


def types_of(shares):
    """Review strata types: kind -> (exact, examples[, reachable])."""
    return {kind: {"exact": v[0], "examples": v[1], "reachable": v[2] if len(v) > 2 else True}
            for kind, v in shares.items()}


def review(kept=PHYSIK, candidate=None, subject="Physik", hits=(3, 5)):
    """A lesson review of an expert round; ``kept`` are the types of its
    baseline (the kept model), ``candidate`` the candidate's."""
    def side(nll):
        return {"exact": 0, "examples": 16, "nll": nll,
                "domains": {subject: {"exact": 0, "examples": 16, "nll": nll}}}

    def strata(k, types):
        return {"validation": {"domains": {subject: {"examples": 16, "exact": k, "reachable": 16,
                                                     "reachable_exact": k}},
                               "reachable_share": 1.0, "types": types_of(types)}}

    return {"candidate": side(1.0), "baseline": side(0.9),
            "strata": strata(hits[0], candidate or {}), "baseline_strata": strata(hits[1], kept),
            "nll_gain": -0.1, "candidate_sha256": "c" * 64, "error_observations": {},
            "scope": "test"}


def recorded(home, name, data="X", stage=0, accepted=False, report=None, start=None,
             **fields):
    """A recorded round of ``home``: round.json with its data digest before
    practice, bundle and review; ``stage`` the ladder step it ran (0: an
    ordinary or legacy round); ``start`` writes the training plan's start."""
    folder = home / "rounds" / name
    review_dir = folder / "review-x"
    review_dir.mkdir(parents=True)
    (review_dir / "model.npz").write_bytes(b"bundle " + name.encode())
    learningplan.write(review_dir / "report.json", report or review())
    meta = {"level": 8, "lr": 0.0003, "data_sha256": data}
    record = {"level": 8, "lr": 0.0003, "accepted": accepted, "relative_nll_gain": 0.0,
              "strategy_selection": OWNER_DEFAULT}
    if stage:
        ladder = {"stage": stage, "rejected": 3, "generation": 1, "types": [], "steps": 2 * STEPS}
        meta |= {"data_sha256": "practice " + data, "base_data_sha256": data, "escalation": ladder}
        record["escalation"] = ladder
    learningplan.write(folder / "round.json", meta)
    (folder / "strategies").mkdir()  # its pilots compared the owner's pair of 23.11.2026
    learningplan.write(folder / "strategies" / "plan.json", {"rates": list(learningplan.PILOT_RATES)})
    if start:
        (folder / "training").mkdir()
        learningplan.write(folder / "training" / "plan.json",
                           {"initialize_sha256": start, "data_sha256": data, "lr": 0.0003})
    for key, path in (("bundle", review_dir / "model.npz"), ("report", review_dir / "report.json")):
        record |= {key: str(path.relative_to(home)), key + "_sha256": learningplan.digest(path)}
    return record | fields


def numbers(text):
    return [int(n) for n in re.findall(r"\d+", text)]


def expected_answer(family):
    """The number a practice row must answer, recomputed from its family."""
    kind, rest = family.split(":", 1)
    if kind in ("transfer-list-sum", "py-max"):
        values = json.loads(rest)
        return sum(values) if kind == "transfer-list-sum" else max(values)
    if kind == "py-index":
        values, index = rest.rsplit(":", 1)
        return json.loads(values)[int(index)]
    if kind == "sources":
        return len(set(rest))
    a, *b = map(int, rest.split(":"))
    return {"mul": lambda: a * b[0], "addition": lambda: a + b[0],
            "subtraction": lambda: a - b[0], "linear": lambda: b[0],
            "convert-min": lambda: 60 * a, "convert-km": lambda: 1000 * a,
            "py-mod": lambda: a % b[0]}[kind]()


class LadderRuleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        self.plan = {"subject": "Physik", "steps": STEPS}
        self.count = 0

    def round(self, **fields):
        self.count += 1
        return recorded(self.home, f"r{self.count}", **fields)

    def rejected(self, count, **fields):
        return [self.round(**fields) for _ in range(count)]

    def ladder(self, rounds, plan=None, base="X"):
        return learningplan.escalation(self.home, {"rounds": rounds}, plan or self.plan, base)

    def stage_after(self, *stages, before=()):
        return (self.ladder(list(before) + [self.round(stage=s) for s in stages]) or {}).get("stage", 0)

    def test_an_expert_trains_harder_after_three_rejections_on_the_same_data(self):
        self.assertIsNone(self.ladder(self.rejected(2)))
        found = self.ladder(self.rejected(3))
        self.assertEqual(found, {"stage": 1, "rejected": 3, "generation": 1,
                                 "types": PHYSIK_WEAK, "steps": 2 * STEPS})
        self.assertNotIn("start", found)

    def test_an_accepted_round_new_data_or_a_new_core_start_resets_the_ladder(self):
        before = self.rejected(3)
        self.assertIsNone(self.ladder(before + [self.round(accepted=True)]))
        self.assertIsNone(self.ladder(before[:2] + [self.round(accepted=True)] + before[2:]))
        legacy = self.round()
        del legacy["accepted"]  # an old record without the field was accepted
        self.assertIsNone(self.ladder([legacy] + self.rejected(2)))
        self.assertIsNone(self.ladder(self.rejected(3), base="Y"))  # new base data
        self.assertIsNone(self.ladder(self.rejected(2) + self.rejected(1, data="Y") + self.rejected(2)))
        # A practice round counts by its data before the practice.
        self.assertEqual(self.ladder(self.rejected(2, stage=1) + self.rejected(1, stage=1))["stage"], 2)
        # follow_core adopted a newer core: the rounds before it are history.
        rounds = self.rejected(3) + self.rejected(2)
        self.assertIsNone(self.ladder(rounds, dict(self.plan, history_rounds=3)))
        self.assertEqual(self.ladder(rounds, dict(self.plan, history_rounds=2))["stage"], 1)

    def test_the_ladder_climbs_from_harder_to_core_to_fresh_and_starts_again(self):
        self.assertEqual(self.stage_after(0, 0, 0, 1, 1, 1), 2)
        self.assertEqual(self.stage_after(0, 0, 0, 1, 1, 1, 2, 2, 2), 3)
        self.assertEqual(self.stage_after(0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3), 1)
        self.assertEqual(self.stage_after(3, 3, 3, 1, 1, 1), 2)
        for stages, stage in (((0, 0, 0, 1), 1), ((0, 0, 0, 1, 1), 1), ((1, 1, 1, 2), 2),
                              ((2, 2, 2, 3, 3), 3), ((3, 3, 3, 1), 1)):
            self.assertEqual(self.stage_after(*stages), stage, stages)
        # Generations count the escalated rounds of the expert's whole life.
        old = [self.round(stage=2), self.round(stage=1, accepted=True)]
        rounds = old + [self.round(stage=s) for s in (0, 0, 0, 1)]
        self.assertEqual(self.ladder(rounds)["generation"], 4)
        self.assertEqual(self.ladder(rounds, dict(self.plan, history_rounds=2))["generation"], 4)
        stages = self.ladder([self.round(stage=s) for s in (1, 1, 1, 2, 2, 2, 3, 3, 3)])
        self.assertEqual((stages["stage"], stages["steps"]), (1, 2 * STEPS))
        three = self.ladder([self.round(stage=s) for s in (2, 2, 2)])
        self.assertEqual((three["stage"], three["steps"]), (3, 3 * STEPS))

    def test_old_rounds_count_as_ordinary_rounds(self):
        found = self.ladder(self.rejected(15))
        self.assertEqual((found["stage"], found["rejected"], found["generation"]), (1, 15, 1))

    def test_weak_types_come_from_the_kept_model(self):
        def weak(kept, candidate=None):
            report = review(kept, candidate)
            return self.ladder([self.round(report=report) for _ in range(3)])["types"]

        kept = PHYSIK | {"unreachable": (0, 10, False), "solved": (9, 9), "empty": (0, 0)}
        self.assertEqual(weak(kept, {"convert-km": (0, 10), "solved": (0, 9)}), PHYSIK_WEAK)
        # Ties by name; nothing below 80 %: every type with a miss.
        self.assertEqual(weak({"b": (1, 10), "a": (1, 10), "c": (9, 9)}), ["a", "b"])
        self.assertEqual(weak({"mul": (9, 10), "addition": (8, 10), "linear": (9, 9)}),
                         ["addition", "mul"])
        self.assertEqual(weak({"mul": (10, 10)}), [])  # more steps only
        # The newest rejected round's review decides.
        rounds = [self.round(report=review({"mul": (1, 10)})) for _ in range(2)]
        rounds.append(self.round(report=review({"linear": (1, 10)})))
        self.assertEqual(self.ladder(rounds)["types"], ["linear"])

    def test_the_core_never_escalates(self):
        rounds = self.rejected(10)
        self.assertIsNone(self.ladder(rounds, {"steps": STEPS}))
        self.assertIsNone(self.ladder(rounds, {"steps": STEPS, "subject": None}))


class PracticeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curriculum = studydata.rows(8, context=256)

    def test_practice_is_new_train_only_families_of_the_weak_types(self):
        fields = {"domain", "question", "answer", "family", "provenance", "license"}
        for subject, kinds in COVERED.items():
            own = [r for r in self.curriculum if r["domain"] == subject]
            families = {r["family"] for r in own}
            questions = {studydata._normalized(r["question"]) for r in own}
            first = studydata.expert_practice(subject, kinds, 1, own, 256)
            counts = Counter(family_type(r["family"]) for r in first)
            self.assertEqual(sorted(counts), sorted(kinds), subject)
            self.assertLessEqual(max(counts.values()), studydata.EXPERT_PRACTICE)
            self.assertEqual(len({r["family"] for r in first}), len(first))
            self.assertEqual(len({studydata._normalized(r["question"]) for r in first}), len(first))
            for row in first:
                family, question = row["family"], row["question"]
                self.assertEqual(set(row), fields)
                self.assertEqual(row["domain"], subject)
                self.assertTrue(question.startswith(f"[{subject}] "))
                self.assertEqual(split_for(family), "train", family)
                self.assertNotIn(family, families)
                self.assertNotIn(studydata._normalized(question), questions)
                self.assertLessEqual(len((prompt(question, subject) + row["answer"]).encode()) + 1, 256)
                self.assertEqual(numbers(row["answer"])[-1], expected_answer(family), row)
                if family_type(family) not in ("sources", "linear"):
                    self.assertEqual(Counter(numbers(family)) - Counter(numbers(question)), Counter(),
                                     row)  # the question asks what the family holds
                self.assertIn("generation 1", row["provenance"])
            self.assertEqual(first, studydata.expert_practice(subject, kinds, 1, own, 256))
            second = studydata.expert_practice(subject, kinds, 2, own, 256)
            self.assertNotEqual({r["family"] for r in first}, {r["family"] for r in second})
        self.assertEqual(Counter(family_type(r["family"]) for r in studydata.expert_practice(
            "Physik", PHYSIK_WEAK, 1, [], 256)), dict.fromkeys(PHYSIK_WEAK, 400))
        for subject, kinds in (("Sprache", ["reverse", "alpha-order"]), ("Logik", ["bool-expr"]),
                               ("Physik", ["py-index", "unknown"]), ("Forschung", ["replication"]),
                               ("Mathematik", [])):
            self.assertEqual(studydata.expert_practice(subject, kinds, 1, [], 256), [], subject)

    def test_rows_that_do_not_fit_the_context_are_left_out(self):
        def size(row):
            return len((prompt(row["question"], "Physik") + row["answer"]).encode()) + 1

        wide = studydata.expert_practice("Physik", ["transfer-list-sum"], 1, [], 256)
        rows = studydata.expert_practice("Physik", ["transfer-list-sum"], 1, [], 150)
        self.assertTrue(rows)
        self.assertTrue(all(size(r) <= 150 for r in rows))
        too_long = [r for r in wide if size(r) > 150]
        self.assertTrue(too_long)
        self.assertFalse({r["family"] for r in too_long} & {r["family"] for r in rows})


def select(path, splits):
    with sqlite3.connect(path) as db:
        return db.execute(
            "SELECT split, idx, domain, question, answer, family, provenance, license FROM samples"
            f" WHERE split IN ({','.join('?' * len(splits))}) ORDER BY split, idx",
            splits).fetchall()


@unittest.skipUnless(sys.platform == "linux", "Linux learning supervisor")
class PrepareTests(unittest.TestCase):
    """prepare_round of an expert in the controlled mode (no trainer, no torch)."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "config.json").write_text(json.dumps(TINY))
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("UGIN_HOME", None)  # no fact base rows
        self.core = self.root / "learning"
        learningplan.initialize(self.core, rounds=1, steps=STEPS, config=self.root / "config.json")
        self.home = self.core / "experts" / "Physik"
        self.expert(self.home)

    def expert(self, home):
        learningplan.initialize(home, rounds=1, steps=STEPS, config=self.root / "config.json",
                                subject="Physik")
        state = learningplan.read(home / "state.json") | {"level": 8}
        learningplan.write(home / "state.json", state)

    def prepare(self, rounds=(), home=None):
        home = home or self.home
        state = learningplan.read(home / "state.json") | {"rounds": list(rounds)}
        folder = learningplan.prepare_round(home, state, learningplan.plan_at(home))
        return folder, learningplan.read(folder / "round.json")

    def test_a_harder_round_adds_practice_and_keeps_validation_and_sealed(self):
        ordinary, plain = self.prepare()
        self.assertNotIn("escalation", plain)
        self.assertNotIn("base_data_sha256", plain)
        base = plain["data_sha256"]
        rounds = [recorded(self.home, f"r{i}", data=base) for i in range(3)]
        folder, metadata = self.prepare(rounds)
        ladder = metadata["escalation"]
        self.assertEqual((ladder["stage"], ladder["generation"], ladder["steps"], ladder["rejected"]),
                         (1, 1, 2 * STEPS, 3))
        self.assertEqual(ladder["types"], PHYSIK_WEAK)
        self.assertNotIn("start", ladder)
        self.assertEqual(metadata["base_data_sha256"], base)
        self.assertNotEqual(metadata["data_sha256"], base)
        self.assertEqual(metadata["data_sha256"], learningplan.digest(folder / "data.sqlite"))
        held = ("validation", "sealed")
        self.assertEqual(select(folder / "data.sqlite", held), select(ordinary / "data.sqlite", held))
        # Every train row keeps its index: the review's recall sample stays the same.
        before = select(ordinary / "data.sqlite", ("train",))
        after = select(folder / "data.sqlite", ("train",))
        self.assertEqual(after[:len(before)], before)
        added = after[len(before):]
        self.assertEqual(len(added), ladder["practice_rows"])
        self.assertEqual({family_type(row[5]) for row in added}, set(PHYSIK_WEAK))
        self.assertTrue(all(row[6] == "UGIN expert practice, generation 1, exakt berechnet"
                            for row in added))
        self.assertTrue(ladder["reason"].startswith(
            "3 abgelehnte Runden mit gleichen Daten und gleichem Modell: härter "
            f"({2 * STEPS} Schritte, {len(added)} Übungsaufgaben zu "
            "transfer-list-sum, convert-min, mul, addition)"), ladder["reason"])
        # The next rejection on it still counts: same base data, stage 1.
        rounds.append(recorded(self.home, "r3", data=base, stage=1))
        _, metadata = self.prepare(rounds)
        self.assertEqual((metadata["escalation"]["stage"], metadata["escalation"]["generation"]),
                         (1, 2))
        self.assertEqual(metadata["base_data_sha256"], base)

    def test_the_ladder_never_stops_learning(self):
        ordinary, plain = self.prepare()
        rounds = [recorded(self.home, f"r{i}", data=plain["data_sha256"]) for i in range(3)]
        with mock.patch.object(learningplan, "escalation", side_effect=RuntimeError("kaputt")):
            _, metadata = self.prepare(rounds)
        self.assertNotIn("escalation", metadata)
        self.assertEqual(metadata["data_sha256"], plain["data_sha256"])
        # Practice prepare refuses (here: a question of the curriculum with
        # another family): the round goes without, same data as before.
        first = json.loads((ordinary / "source.jsonl").read_text().splitlines()[0])
        clash = dict(first, family="transfer-list-sum:[1]")
        with mock.patch.object(studydata, "expert_practice", return_value=[clash]):
            folder, metadata = self.prepare(rounds)
        self.assertEqual(metadata["escalation"]["practice_rows"], 0)
        self.assertEqual(metadata["data_sha256"], plain["data_sha256"])
        self.assertIn("ohne Übungsaufgaben", metadata["escalation"]["reason"])
        with mock.patch.object(studydata, "expert_practice", side_effect=KeyError("bug")):
            _, metadata = self.prepare(rounds)
        self.assertEqual(metadata["escalation"]["practice_rows"], 0)
        # Anything else failing inside the escalation (here the prepare with
        # practice): an ordinary round on the base data, nothing left behind.
        real, calls = modeldata.prepare, []

        def fails_with_practice(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise sqlite3.OperationalError("disk I/O error")
            return real(*args, **kwargs)

        with mock.patch.object(modeldata, "prepare", side_effect=fails_with_practice):
            folder, metadata = self.prepare(rounds)
        self.assertEqual(len(calls), 3)
        self.assertNotIn("escalation", metadata)
        self.assertEqual(metadata["data_sha256"], plain["data_sha256"])
        self.assertEqual((folder / "source.jsonl").read_text(),
                         (ordinary / "source.jsonl").read_text())
        self.assertFalse((folder / "start.npz").exists())

    def test_a_core_rebuild_copies_the_core_live_model_and_pins_it(self):
        live = recorded(self.core, "c0", accepted=True)
        state = learningplan.read(self.core / "state.json") | {"rounds": [live]}
        learningplan.write(self.core / "state.json", state)
        _, plain = self.prepare()
        rounds = [recorded(self.home, f"r{i}", data=plain["data_sha256"], stage=1) for i in range(3)]
        folder, metadata = self.prepare(rounds)
        ladder = metadata["escalation"]
        self.assertEqual((ladder["stage"], ladder["steps"]), (2, 2 * STEPS))
        self.assertEqual((folder / "start.npz").read_bytes(), (self.core / live["bundle"]).read_bytes())
        self.assertEqual(ladder["start"], live["bundle_sha256"])
        self.assertIn(": neu aus dem Kern (", ladder["reason"])
        # Stage 3: fresh weights, also with a core.
        rounds += [recorded(self.home, f"r{i}", data=plain["data_sha256"], stage=2)
                   for i in range(3, 6)]
        folder, metadata = self.prepare(rounds)
        self.assertEqual((metadata["escalation"]["stage"], metadata["escalation"]["start"]), (3, None))
        self.assertEqual(metadata["escalation"]["steps"], 3 * STEPS)
        self.assertFalse((folder / "start.npz").exists())
        # Without a core (or an unreadable one) a stage-2 rebuild starts fresh.
        alone = self.root / "alone"
        self.expert(alone)
        for home in (alone, self.home):
            with mock.patch.object(learningplan, "plan_at", wraps=learningplan.plan_at) as plan_at:
                if home == self.home:
                    plan_at.side_effect = lambda path: (_ for _ in ()).throw(ValueError("x")) \
                        if path == self.core else learningplan.plan_at.__wrapped__(path)
                ladder = learningplan.escalate(
                    home, {"subject": "Physik"}, self.root, [],
                    {"stage": 2, "rejected": 3, "generation": 7, "types": [], "steps": 2 * STEPS})
            self.assertIsNone(ladder["start"])
            self.assertFalse((self.root / "start.npz").exists())
            self.assertTrue(ladder["reason"].endswith(
                f"({2 * STEPS} Schritte, ohne Übungsaufgaben; kein Kernmodell, frische Gewichte)"),
                ladder["reason"])


def exploration(status):
    return {"research_generation": {"status": status}, "research_reviews": [],
            "architecture_search": {"selected": None}}


@unittest.skipUnless(sys.platform == "linux", "Linux learning supervisor")
class RebuildRoundTests(unittest.TestCase):
    """One expert round on a ladder step, every task stubbed."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "config.json").write_text(json.dumps(TINY))
        self.home = self.root / "experts" / "Physik"
        learningplan.initialize(self.home, rounds=1, steps=STEPS, config=self.root / "config.json",
                                subject="Physik")
        self.kept = recorded(self.home, "r0", accepted=True)
        # Pilots ran on the kept model: an ordinary round would skip its own.
        self.prior = [self.kept, recorded(self.home, "r1", start=self.kept["bundle_sha256"])]
        self.folder = self.home / "rounds" / "current"
        self.folder.mkdir()
        (self.folder / "data.sqlite").write_bytes(b"data with practice")

    def round(self, stage, start=b"core model", tamper=False):
        ladder = {"stage": stage, "rejected": 3, "generation": 1, "types": PHYSIK_WEAK,
                  "steps": learningplan.STAGE_STEPS[stage] * STEPS, "practice_rows": 1600,
                  "reason": "test"}
        if stage >= 2:
            if stage == 2:
                (self.folder / "start.npz").write_bytes(start)
            ladder["start"] = learningplan.digest(self.folder / "start.npz") if stage == 2 else None
            if tamper:
                (self.folder / "start.npz").write_bytes(b"another model")
        learningplan.write(self.folder / "round.json", {
            "level": 8, "lr": 0.001, "data_sha256": learningplan.digest(self.folder / "data.sqlite"),
            "base_data_sha256": "X", "review_limit": 48, "focus_domain": "Physik",
            "escalation": ladder})
        state = learningplan.read(self.home / "state.json") | {"rounds": list(self.prior)}
        learningplan.write(self.home / "state.json", state)
        learningplan.extend(self.home, len(self.prior))
        learningplan.command(self.home, "run")
        self.calls, self.inits = [], []

        def task(name, args, *rest, **kwargs):
            args = [str(a) for a in args]
            self.calls.append((name, args))
            output = Path(args[args.index("--output") + 1])
            if name == "lesson-review":
                learningplan.write(output, review())
            elif name == "export":
                output.write_bytes(b"bundle current")

        def initialize_directory(factory, path, *args, **kwargs):
            self.inits.append((factory, Path(path), kwargs))
            path.mkdir(parents=True)
            start = kwargs.get("initializer")
            if factory is metastudy.initialize:
                if start:
                    shutil.copyfile(start, path / "initial.npz")
            else:
                learningplan.write(path / "plan.json", {
                    "initialize_sha256": learningplan.digest(start) if start else None,
                    "data_sha256": learningplan.digest(args[1]), "lr": kwargs["lr"]})
            (path / "plan.sha256").write_text("stub\n")

        def compare(experiment, **kwargs):
            if not (experiment / "initial.npz").exists():  # metastudy's fresh weights
                (experiment / "initial.npz").write_bytes(b"fresh weights")
            learningplan.write(experiment / "state.json", {"phase": "completed", "trials": []})
            return {"phase": "completed", "selected_lr": None}

        with (
            mock.patch.object(learningplan, "prepare_round", return_value=self.folder),
            mock.patch.object(learningplan, "initialize_directory", initialize_directory),
            mock.patch.object(metastudy, "run", side_effect=compare) as self.pilots,
            mock.patch.object(learningplan, "train_command"),
            mock.patch.object(learningplan, "run_training", return_value={"state": "completed"}),
            mock.patch.object(learningplan, "latest", return_value=(1, self.root / "c.pt")),
            mock.patch.object(learningplan, "best_checkpoint", return_value=(None, None)),
            mock.patch.object(learningplan, "bounded_task", side_effect=task),
            mock.patch.object(learningplan, "remember"),
        ):
            return learningplan.run(self.home, max_seconds=60)

    def factory(self, kind):
        return [kw for factory, _, kw in self.inits if (factory is metastudy.initialize) == kind]

    def reviewed_against(self):
        args = next(args for name, args in self.calls if name == "lesson-review")
        return Path(args[args.index("--baseline") + 1])

    def test_a_rebuild_trains_from_its_start_and_is_reviewed_against_the_kept_model(self):
        start = self.folder / "start.npz"
        result = self.round(2)
        self.assertEqual(result["phase"], "budget_complete", result.get("error"))
        self.assertEqual([kw["initializer"] for kw in self.factory(True)], [start])
        self.assertEqual(self.pilots.call_count, 1)  # a rebuild is a new start
        training = self.factory(False)[0]
        self.assertEqual(training["steps"], 2 * STEPS)
        self.assertEqual(training["initializer"], self.folder / "strategies/initial.npz")
        record = result["rounds"][-1]
        self.assertEqual(record["escalation"], learningplan.read(self.folder / "round.json")["escalation"])
        # The pilots' copy of the pinned start is what the candidate trained from.
        self.assertEqual(learningplan.read(self.folder / "training/plan.json")["initialize_sha256"],
                         record["escalation"]["start"])
        self.assertEqual(record["escalation"]["start"], hashlib.sha256(b"core model").hexdigest())
        self.assertFalse(record["accepted"])
        self.assertFalse(start.exists())  # a rejected rebuild keeps no start

    def test_a_fresh_rebuild_starts_from_new_weights(self):
        result = self.round(3)
        self.assertEqual(result["phase"], "budget_complete", result.get("error"))
        self.assertEqual([kw["initializer"] for kw in self.factory(True)], [None])
        training = self.factory(False)[0]
        self.assertEqual(training["steps"], 3 * STEPS)
        self.assertEqual(training["procedure"]["warmup"], min(100, 3 * STEPS // 10))
        self.assertEqual(training["eval_every"], min(learningplan.EVAL_EVERY, 3 * STEPS))
        self.assertEqual(self.reviewed_against(), self.home / self.kept["bundle"])
        self.assertEqual(result["rounds"][-1]["escalation"]["start"], None)

    def test_a_harder_round_keeps_the_start_and_may_skip_its_pilots(self):
        result = self.round(1)
        self.assertEqual(result["phase"], "budget_complete", result.get("error"))
        self.assertEqual(self.pilots.call_count, 0)
        training = self.factory(False)[0]
        self.assertEqual((training["steps"], training["lr"]), (2 * STEPS, 0.0003))
        self.assertEqual(training["initializer"], self.home / self.kept["bundle"])
        self.assertEqual(self.reviewed_against(), self.home / self.kept["bundle"])
        self.assertEqual(result["rounds"][-1]["escalation"]["stage"], 1)

    def test_a_changed_rebuild_start_stops_the_round(self):
        with self.assertRaisesRegex(ValueError, "Rebuild start changed"):
            self.round(2, tamper=True)
        state = learningplan.read(self.home / "state.json")
        self.assertEqual((state["phase"], state["error"]), ("error", "Rebuild start changed"))
        self.assertEqual(self.inits, [])


@unittest.skipUnless(sys.platform == "linux", "Linux learning supervisor")
class LineageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        (root / "config.json").write_text(json.dumps(TINY))
        self.home = root / "experts" / "Physik"
        learningplan.initialize(self.home, rounds=1, steps=STEPS, config=root / "config.json",
                                subject="Physik")
        self.plan = learningplan.plan_at(self.home)

    def live(self, stage):
        """r0 accepted, then the live round r1, accepted on ``stage``."""
        r0 = recorded(self.home, "r0", accepted=True)
        r1 = recorded(self.home, "r1", accepted=True)
        folder = (self.home / r1["bundle"]).parent.parent
        (folder / "start.npz").write_bytes(b"core copy")
        (folder / "review-x" / "calibrated.pt").write_bytes(b"kept checkpoint")
        r1["candidate_sha256"] = learningplan.digest(folder / "review-x" / "calibrated.pt")
        if stage:
            r1["escalation"] = {"stage": stage, "start": None}
            if stage == 2:
                r1["escalation"]["start"] = learningplan.digest(folder / "start.npz")
        state = learningplan.read(self.home / "state.json") | {"rounds": [r0, r1]}
        learningplan.write(self.home / "state.json", state)
        return state, r0, folder

    def test_takeover_gets_the_true_initializer_of_a_rebuilt_expert(self):
        state, r0, folder = self.live(2)
        live = self.home / state["rounds"][1]["bundle"]
        self.assertEqual(learningplan._in_use(self.home, state, self.plan),
                         (1, live, folder / "start.npz"))
        self.assertEqual(learningplan._candidate(self.home),
                         (folder / "review-x" / "calibrated.pt", live, folder / "data.sqlite",
                          folder / "start.npz"))
        (folder / "start.npz").write_bytes(b"another model")
        self.assertIsNone(learningplan._candidate(self.home))
        (folder / "start.npz").unlink()
        self.assertIsNone(learningplan._candidate(self.home))

    def test_a_fresh_rebuild_and_an_ordinary_round_keep_their_initializers(self):
        state, r0, folder = self.live(3)
        self.assertIsNone(learningplan._in_use(self.home, state, self.plan)[2])
        self.assertIsNone(learningplan._candidate(self.home)[3])
        shutil.rmtree(self.home / "rounds")
        state, r0, folder = self.live(0)
        self.assertEqual(learningplan._in_use(self.home, state, self.plan)[2], self.home / r0["bundle"])
        self.assertEqual(learningplan._candidate(self.home)[3], self.home / r0["bundle"])


@unittest.skipUnless(TORCH, "Optional model training dependency is not installed")
class TrainedLineageTests(unittest.TestCase):
    """Real one-step trainings in this process (CPU, no trainer service)."""

    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps(TINY))

    def data(self, name, rows):
        (self.root / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        prepare(self.root / f"{name}.jsonl", self.root / f"{name}.sqlite", TINY["context"])
        return self.root / f"{name}.sqlite"

    def trained(self, name, data, start):
        args = argparse.Namespace(
            config=str(self.config), data=str(data), output=str(self.root / name), device="cpu",
            precision="float32", steps=1, batch=1, accumulate=1, lr=0.001, warmup=0, seed=13,
            eval_every=1, eval_limit=1, resume=None, initialize=None,
            initialize_bundle=str(start) if start else None)
        with contextlib.redirect_stdout(io.StringIO()):
            train(args)
        checkpoint = self.root / name / "step-000000001.pt"
        export_bundle(load_checkpoint(checkpoint, "cpu")[0], self.root / f"{name}.npz",
                      file_digest(checkpoint))
        return self.root / f"{name}.npz"

    def test_a_rebuilt_expert_keeps_a_verifiable_lineage(self):
        curriculum = [r for r in studydata.rows(8, context=TINY["context"])
                      if r["domain"] == "Physik"]
        practice = studydata.expert_practice("Physik", ["convert-min"], 1, curriculum,
                                             TINY["context"])[:20]
        fresh = build_model(configuration(TINY))  # lessonworker initialize
        fresh.training_history, fresh.history_complete = [], True
        export_bundle(fresh, self.root / "fresh.npz", file_digest(self.config))
        core = self.trained("core", self.data("core", curriculum[::2]), self.root / "fresh.npz")
        kept = self.trained("kept", self.data("expert", curriculum), core)
        data = self.data("practice", curriculum + practice)

        def verified(candidate, start):
            return lineage.verify_extension(load_bundle(candidate)[0], data,
                                            load_bundle(start)[0] if start else None)

        rebuilt = self.trained("stage2", data, core)  # start.npz: the core's live model
        self.assertTrue(verified(rebuilt, core))
        with self.assertRaisesRegex(ValueError, "lineage differs"):
            verified(rebuilt, kept)  # the initializer _in_use named before the ladder
        fresh_start = self.trained("stage3", data, self.root / "fresh.npz")
        self.assertTrue(verified(fresh_start, None))


class PruneTests(unittest.TestCase):
    def test_prune_keeps_the_start_only_with_the_kept_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            names = ("start.npz", "training/initialize.npz", "strategies/initial.npz",
                     "training/attempts/a/step-100.pt", "review-x/calibrated.pt", "review-x/model.npz")
            for name in names:
                (folder / name).parent.mkdir(parents=True, exist_ok=True)
                (folder / name).write_bytes(b"x")
            keep = folder / "review-x" / "calibrated.pt"
            learningplan.prune(folder, keep=keep)
            left = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())
            self.assertEqual(left, ["review-x/calibrated.pt", "review-x/model.npz", "start.npz"])
            learningplan.prune(folder)
            left = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())
            self.assertEqual(left, ["review-x/model.npz"])


if __name__ == "__main__":
    unittest.main()

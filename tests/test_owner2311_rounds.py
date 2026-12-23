"""Owner decisions 23.11.2026 on the learning rounds: (1) strategy pilots on a
new start and every fifth round with the pair 1e-4/3e-4; (5) the focus after
a rejected round comes from the kept model, and a domain without own
progress in its last three focus rounds on the start yields it; (6) new
planning practice chains after four rejected rounds on identical inputs;
(8) rejected rounds explore only every tenth round while the research
generation stays invalid."""

import itertools
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ugin import learningplan, metastudy, topics
from ugin.modeldata import split_for

TINY = {"width": 16, "layers": 1, "heads": 2, "context": 192, "expansion": 3,
        "checkpoint_blocks": False}
OWNER_DEFAULT, VALIDATED = learningplan.PILOTS_RAN[1], learningplan.PILOTS_RAN[0]
SKIPPED = learningplan.PILOTS_SKIPPED


def strata(hits, n=16):
    """Review strata: per domain ``hits[domain]`` of n reachable items solved."""
    return {"validation": {"domains": {d: {"examples": n, "exact": k, "reachable": n,
                                           "reachable_exact": k} for d, k in hits.items()},
                           "reachable_share": 1.0, "types": {}}}


def review(candidate=None, baseline=None, **extra):
    """A lesson review; the score of a side is the sum of its strata hits."""
    candidate = {"Mathematik": 10} if candidate is None else candidate
    baseline = {"Mathematik": 5} if baseline is None else baseline

    def side(value):
        return {"exact": 0, "examples": 96, "nll": value,
                "domains": {d: {"exact": 0, "examples": 16, "nll": value}
                            for d in learningplan.GATE_DOMAINS}}

    return {"candidate": side(1.0), "baseline": side(2.0), "strata": strata(candidate),
            "baseline_strata": strata(baseline), "nll_gain": 1.0, "candidate_sha256": "c" * 64,
            "error_observations": {}, "scope": "test"} | extra


REJECTED = review({"Mathematik": 3}, {"Mathematik": 5})


def recorded(home, name, start="S", data="D", accepted=False, report=None,
             rates=(0.0001, 0.0003), **fields):
    """A recorded round of ``home``: its bundle, review, the pilots' rates and
    (unless start is None) the training plan.json naming the start and data it
    trained from."""
    folder = home / "rounds" / name
    review_dir = folder / "review-x"
    review_dir.mkdir(parents=True)
    (folder / "strategies").mkdir()
    learningplan.write(folder / "strategies" / "plan.json", {"rates": list(rates)})
    (review_dir / "model.npz").write_bytes(b"bundle " + name.encode())
    learningplan.write(review_dir / "report.json", REJECTED if report is None else report)
    if start is not None:
        (folder / "training").mkdir()
        learningplan.write(folder / "training" / "plan.json",
                           {"initialize_sha256": start, "data_sha256": data, "lr": 0.0003})
    record = {"level": 0, "lr": 0.0003, "accepted": accepted, "relative_nll_gain": 0.0,
              "strategy_selection": OWNER_DEFAULT}
    for key, path in (("bundle", review_dir / "model.npz"), ("report", review_dir / "report.json")):
        record |= {key: str(path.relative_to(home)), key + "_sha256": learningplan.digest(path)}
    return record | fields


class PilotRuleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        self.plan = {"initialize_sha256": "S"}

    def rounds(self, *selections, start="S"):
        count = len(list((self.home / "rounds").glob("*"))) if (self.home / "rounds").is_dir() else 0
        return [recorded(self.home, f"r{count + i}", start=start, strategy_selection=s)
                for i, s in enumerate(selections)]

    def reuse(self, rounds, plan=None):
        return learningplan.pilot_reuse(self.home, {"rounds": rounds}, plan or self.plan)

    def test_pilot_rates_are_1e4_and_3e4(self):
        self.assertEqual(learningplan.PILOT_RATES, (0.0001, 0.0003))
        self.assertEqual(learningplan.PILOT_EVERY, 5)

    def test_pilots_run_on_the_first_round_of_a_start(self):
        rounds = self.rounds(OWNER_DEFAULT)
        rounds[0].update(accepted=True)  # the next start is its bundle, it trained from S
        self.assertEqual(learningplan.start_sha256({"rounds": rounds}, self.plan),
                         rounds[0]["bundle_sha256"])
        self.assertIsNone(self.reuse(rounds))
        self.assertIsNone(self.reuse([]))

    def test_pilots_skip_four_rounds_then_rerun(self):
        self.assertEqual(self.reuse(self.rounds(OWNER_DEFAULT)), {"lr": 0.0003, "round": 0})
        rounds = self.rounds(OWNER_DEFAULT, SKIPPED, SKIPPED, SKIPPED)
        self.assertEqual(self.reuse(rounds), {"lr": 0.0003, "round": 0})
        self.assertIsNone(self.reuse(rounds + self.rounds(SKIPPED)))
        # On an unchanged start: pilots, four skips, pilots, ...
        history = []
        for _ in range(11):
            history += self.rounds(SKIPPED if self.reuse(history) else OWNER_DEFAULT)
        self.assertEqual([r["strategy_selection"] == OWNER_DEFAULT for r in history],
                         [True, False, False, False, False] * 2 + [True])

    def test_skip_reuses_the_newest_pilot_choice(self):
        rounds = self.rounds(OWNER_DEFAULT, VALIDATED, SKIPPED)
        rounds[1]["lr"] = 0.0001
        self.assertEqual(self.reuse(rounds), {"lr": 0.0001, "round": 1})
        rounds[1]["lr"] = 0.001  # chosen from the pair before 23.11.2026
        self.assertIsNone(self.reuse(rounds))
        # 1e-4 won against 1e-3 before 23.11.2026, never against 3e-4: pilots run.
        old = recorded(self.home, "old-pair", rates=(0.0001, 0.001), lr=0.0001,
                       strategy_selection=VALIDATED)
        self.assertIsNone(self.reuse([old, *self.rounds(SKIPPED)]))

    def test_no_skip_without_start_or_with_unknown_history(self):
        rounds = self.rounds(OWNER_DEFAULT)
        self.assertIsNone(self.reuse(rounds, {"schema": 2}))  # fresh weights
        self.assertIsNone(self.reuse(rounds, {"history_rounds": 0, "start": None}))
        upgraded = {"history_rounds": 0, "start": {"bundle": "starts/s.npz", "sha256": "S"}}
        self.assertEqual(self.reuse(rounds, upgraded), {"lr": 0.0003, "round": 0})
        self.assertIsNone(self.reuse(self.rounds("adaptive_history")))
        self.assertIsNone(self.reuse(self.rounds(OWNER_DEFAULT, "expert_ladder")))
        (self.home / rounds[0]["bundle"]).parent.parent.joinpath("training/plan.json").unlink()
        self.assertIsNone(self.reuse(rounds))


@unittest.skipUnless(sys.platform == "linux", "Linux learning supervisor")
class RoundCase(unittest.TestCase):
    """One supervisor round after recorded ones, every task stubbed."""

    mode, explore = "controlled", False

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "config.json").write_text(json.dumps(TINY))
        self.home = self.root / "learning"
        learningplan.initialize(self.home, rounds=1, steps=1, config=self.root / "config.json",
                                strategy_mode=self.mode, explore=self.explore)
        self.folder = self.home / "rounds" / "current"
        self.folder.mkdir()
        (self.folder / "data.sqlite").write_bytes(b"current data")
        self.data = learningplan.digest(self.folder / "data.sqlite")

    def round(self, report, prior=(), metadata=None, pilots=None, state=None):
        if prior or state:
            current = learningplan.read(self.home / "state.json")
            learningplan.write(self.home / "state.json",
                               current | {"rounds": list(prior)} | (state or {}))
        if prior:
            learningplan.extend(self.home, len(prior))
        if not (self.folder / "round.json").exists():
            learningplan.write(self.folder / "round.json", {
                "level": 0, "lr": 0.001, "data_sha256": self.data, "review_limit": 96,
                "focus_domain": "Mathematik"} | (metadata or {}))
        learningplan.command(self.home, "run")
        self.calls, self.inits = [], []

        def task(name, args, *rest, **kwargs):
            args = [str(a) for a in args]
            self.calls.append((name, args))
            output = Path(args[args.index("--output") + 1])
            if name == "lesson-review":
                learningplan.write(output, report)
            elif name == "export":
                output.write_bytes(b"bundle current")
            elif name == "explore":
                output.mkdir(parents=True)
                learningplan.write(output / "report.json", exploration("invalid_generation"))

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
            learningplan.write(experiment / "state.json", {"phase": "completed", "trials": []})
            return {"phase": "completed", "selected_lr": None}

        with (
            mock.patch.object(learningplan, "prepare_round", return_value=self.folder),
            mock.patch.object(learningplan, "initialize_directory", initialize_directory),
            mock.patch.object(metastudy, "run", side_effect=pilots or compare) as self.pilots,
            mock.patch.object(learningplan, "train_command"),
            mock.patch.object(learningplan, "run_training", return_value={"state": "completed"}),
            mock.patch.object(learningplan, "latest", return_value=(1, self.root / "c.pt")),
            mock.patch.object(learningplan, "best_checkpoint", return_value=(None, None)),
            mock.patch.object(learningplan, "bounded_task", side_effect=task),
            mock.patch.object(learningplan, "remember"),
        ):
            result = learningplan.run(self.home, max_seconds=60)
        self.assertEqual(result["phase"], "budget_complete", result.get("error"))
        return result

    def training(self):
        return next(kw for factory, _, kw in self.inits if factory is not metastudy.initialize)

    def metadata(self):
        return learningplan.read(self.folder / "round.json")


def exploration(status):
    return {"research_generation": {"status": status}, "research_reviews": [],
            "architecture_search": {"selected": None}}


class PilotRoundTests(RoundCase):
    def start(self):
        """R0 accepted (the start), R1 rejected on it with the owner default."""
        r0 = recorded(self.home, "r0", start="S0", accepted=True)
        r1 = recorded(self.home, "r1", start=r0["bundle_sha256"], data="D1")
        return [r0, r1]

    def test_pilot_rates_are_1e4_and_3e4(self):
        r0 = recorded(self.home, "r0", start="S0", accepted=True)
        result = self.round(REJECTED, [r0])  # the first round on R0's bundle
        pilots = [kw for factory, _, kw in self.inits if factory is metastudy.initialize]
        self.assertEqual([kw["rates"] for kw in pilots], [learningplan.PILOT_RATES])
        self.assertEqual(self.training()["initializer"], self.folder / "strategies/initial.npz")
        self.assertEqual(self.pilots.call_count, 1)
        self.assertEqual(self.metadata()["strategy_selection"], OWNER_DEFAULT)
        self.assertIsNotNone(result["rounds"][-1]["strategy_report"])

    def test_skipped_round_trains_from_the_start_bytes(self):
        prior = self.start()
        result = self.round(REJECTED, prior, pilots=AssertionError("pilots ran"))
        self.assertFalse((self.folder / "strategies").exists())
        training = self.training()
        self.assertEqual(training["initializer"], self.home / prior[0]["bundle"])
        self.assertEqual(training["lr"], 0.0003)
        metadata = self.metadata()
        self.assertEqual((metadata["strategy_selection"], metadata["pilot_round"]), (SKIPPED, 1))
        record = result["rounds"][-1]
        self.assertEqual(record["strategy_selection"], SKIPPED)
        self.assertIsNone(record["strategy_report"])
        self.assertEqual(learningplan.round_inputs(self.home, record),
                         (prior[0]["bundle_sha256"], self.data))

    def test_resume_keeps_the_pilot_decision(self):
        r0 = recorded(self.home, "r0", start="S0", accepted=True)  # pilots would be due
        self.round(REJECTED, [r0], {"strategy_selection": SKIPPED, "lr": 0.0001, "pilot_round": 0},
                   pilots=AssertionError("pilots ran"))
        self.assertEqual(self.training()["lr"], 0.0001)

    def test_begun_pilots_continue(self):
        prior = self.start()  # a skip would be due
        (self.folder / "strategies").mkdir()
        (self.folder / "strategies/plan.sha256").write_text("begun\n")
        shutil.copyfile(self.home / prior[0]["bundle"], self.folder / "strategies/initial.npz")
        self.round(REJECTED, prior)
        self.assertEqual(self.pilots.call_count, 1)
        self.assertEqual(self.metadata()["strategy_selection"], OWNER_DEFAULT)

    def test_a_failing_pilot_history_check_runs_the_pilots(self):
        prior = self.start()
        with mock.patch.object(learningplan, "pilot_reuse", side_effect=RuntimeError("kaputt")):
            self.round(REJECTED, prior)
        self.assertEqual(self.pilots.call_count, 1)
        self.assertEqual(self.metadata()["strategy_selection"], OWNER_DEFAULT)


TRAIN_FAMILY = next(f for f in (f"family-{i}" for i in itertools.count())
                    if split_for(f) == "train")


class FocusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "config.json").write_text(json.dumps(TINY))
        self.home = self.root / "learning"
        learningplan.initialize(self.home, rounds=1, steps=1, config=self.root / "config.json")

    def prepare(self, records):
        state = learningplan.read(self.home / "state.json") | {"rounds": records}
        rows = [{"domain": d, "family": TRAIN_FAMILY, "question": d, "answer": "x"}
                for d in ("Mathematik", "Programmierung")]

        def data(home, state, plan, folder):
            (folder / "data.sqlite").write_bytes(b"rows")
            return rows, {}, []

        with mock.patch.object(learningplan, "round_data", side_effect=data):
            folder = learningplan.prepare_round(self.home, state, learningplan.plan_at(self.home))
        return learningplan.read(folder / "round.json")

    def test_rejected_round_focus_uses_kept_strata(self):
        report = review({"Mathematik": 14, "Programmierung": 2},
                        {"Mathematik": 2, "Programmierung": 14})
        metadata = self.prepare([recorded(self.home, "r0", report=report)])
        self.assertEqual(metadata["focus_domain"], "Mathematik")
        self.assertIn("(14 von 16 falsch): Mathematik", metadata["focus_reason"])
        self.assertTrue(metadata["focus_reason"].endswith(
            " (behaltenes Modell; die letzte Runde wurde abgelehnt)"))
        metadata = self.prepare([recorded(self.home, "r1", report=report, accepted=True)])
        self.assertEqual(metadata["focus_domain"], "Programmierung")
        self.assertNotIn("behaltenes Modell", metadata["focus_reason"])

    def test_unresponsive_needs_three_nonpositive_focus_rounds_on_the_start(self):
        names = (f"r{i}" for i in itertools.count())
        plan = {"initialize_sha256": "S"}

        def focused(gain, domain="Programmierung", **fields):
            report = review({domain: 5 + gain}, {domain: 5})
            return recorded(self.home, next(names), report=report, focus_domain=domain, **fields)

        def unresponsive(*records, plan=plan):
            return learningplan.unresponsive_domains(self.home, {"rounds": list(records)}, plan)

        self.assertEqual(unresponsive(focused(0), focused(-1), focused(0)),
                         {"Programmierung"})
        self.assertEqual(unresponsive(focused(0), focused(1), focused(0)), set())
        self.assertEqual(unresponsive(focused(0), focused(0)), set())
        # Only the newest three of a domain count; other domains keep their own.
        self.assertEqual(unresponsive(focused(5), focused(0), focused(0), focused(-1),
                                      focused(0, "Mathematik")), {"Programmierung"})
        # Rounds on an older start are not counted: an acceptance resets the rule.
        old = focused(0, start="S0", accepted=True)
        newer = [focused(0, start=old["bundle_sha256"]) for _ in range(2)]
        self.assertEqual(unresponsive(old, *newer), set())
        self.assertEqual(unresponsive(old, *newer, focused(-2, start=old["bundle_sha256"])),
                         {"Programmierung"})

    def test_fallback_skips_unresponsive_but_never_all(self):
        home, train = self.root / "topics", {"Mathematik", "Programmierung"}
        home.mkdir()
        report = {"strata": strata({"Mathematik": 28, "Programmierung": 26}, n=37)}

        def focus(unresponsive, report=report):
            return topics.next_focus(home, {}, report, train, unresponsive=frozenset(unresponsive))

        self.assertEqual(focus(())[0], "Programmierung")  # today's pick: 11 of 37 missed
        chosen, reason = focus({"Programmierung"})
        self.assertEqual(chosen, "Mathematik")
        self.assertIn("(9 von 37 falsch): Mathematik", reason)
        self.assertIn("übersprungen: Programmierung", reason)
        self.assertEqual(focus({"Programmierung", "Mathematik"}), focus(()))
        solved = {"strata": strata({"Mathematik": 37, "Programmierung": 26}, n=37)}
        self.assertEqual(focus({"Programmierung"}, solved), focus((), solved))
        topics.wish(home, "Mathematik")  # owner wishes still win
        self.assertEqual(focus({"Mathematik"})[0], "Mathematik")

    def test_focus_history_errors_never_stop_learning(self):
        with (
            mock.patch.object(learningplan, "unresponsive_domains",
                              side_effect=RuntimeError("kaputt")),
            mock.patch.object(topics, "next_focus", wraps=topics.next_focus) as chosen,
        ):
            metadata = self.prepare([recorded(self.home, "r0")])
        self.assertEqual(chosen.call_args.kwargs["unresponsive"], frozenset())
        self.assertEqual(metadata["focus_domain"], "Mathematik")


PLANNING = {"examples": 663, "baseline": 619, "candidate": 620}  # one step: noise
PLANNED = review({"Mathematik": 3}, {"Mathematik": 5}, planning=PLANNING)  # rejected


class PracticeRuleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        self.names = (f"r{i}" for i in itertools.count())

    def rounds(self, n=4, **fields):
        return [recorded(self.home, next(self.names), **fields) for _ in range(n)]

    def test_four_identical_rejections_are_due(self):
        self.assertTrue(learningplan.practice_due(self.home, self.rounds(), {}))
        self.assertTrue(learningplan.practice_due(
            self.home, self.rounds(1, accepted=True) + self.rounds(), {}))

    def test_no_practice_on_mixed_inputs_acceptance_or_experts(self):
        due = learningplan.practice_due
        self.assertFalse(due(self.home, self.rounds(3) + self.rounds(1, data="D2"), {}))
        self.assertFalse(due(self.home, self.rounds(1, start="S2") + self.rounds(3), {}))
        self.assertFalse(due(self.home, self.rounds(3) + self.rounds(1, accepted=True), {}))
        self.assertFalse(due(self.home, self.rounds(3), {}))
        self.assertFalse(due(self.home, self.rounds(), {"subject": "Physik"}))
        self.assertFalse(due(self.home, self.rounds(), {"history_rounds": 1}))
        self.assertFalse(due(self.home, self.rounds(3) + self.rounds(1, start=None), {}))
        with mock.patch.object(learningplan, "PRACTICE_AFTER_REJECTIONS", 0):
            self.assertFalse(due(self.home, self.rounds(), {}))


class PracticeRoundTests(RoundCase):
    mode = "adaptive"

    def practice(self, report, state=None):
        prior = [recorded(self.home, f"r{i}", data=self.data) for i in range(3)]
        (self.folder / "training").mkdir()
        learningplan.write(self.folder / "training/plan.json",
                           {"initialize_sha256": "S", "data_sha256": self.data})
        result = self.round(report, prior, state=state)
        return result, result["rounds"][-1]

    def test_four_identical_rejections_bring_new_practice_chains(self):
        result, record = self.practice(PLANNED)
        self.assertFalse(record["accepted"])
        self.assertEqual((result["planning_practice"], record["planning_practice_reroll"]), (1, 1))

    def test_the_reroll_continues_the_practice_generations(self):
        result, record = self.practice(PLANNED, {"planning_practice": 2})
        self.assertEqual((result["planning_practice"], record["planning_practice_reroll"]), (3, 3))

    def test_no_practice_without_a_planning_review(self):
        result, record = self.practice(REJECTED)
        self.assertNotIn("planning_practice_reroll", record)
        self.assertNotIn("planning_practice", result)

    def test_a_failing_practice_check_keeps_the_round(self):
        with mock.patch.object(learningplan, "practice_due", side_effect=RuntimeError("kaputt")):
            result, record = self.practice(PLANNED)
        self.assertNotIn("planning_practice_reroll", record)
        self.assertEqual(len(result["rounds"]), 4)


def explored(home, name, status="invalid_generation", **fields):
    """A recorded round of ``home`` with an exploration report of ``status``."""
    record = recorded(home, name, **fields)
    report = home / "rounds" / name / "exploration-x" / "report.json"
    report.parent.mkdir()
    learningplan.write(report, exploration(status))
    return record | {"exploration_report": str(report.relative_to(home)),
                     "exploration_report_sha256": learningplan.digest(report)}


class ExplorationRuleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        self.names = (f"r{i}" for i in itertools.count())

    def explored(self, n=1, status="invalid_generation"):
        return [explored(self.home, next(self.names), status) for _ in range(n)]

    def gated(self, n):
        return [recorded(self.home, next(self.names)) for _ in range(n)]

    def due(self, rounds, plan=None, accepted=False):
        return learningplan.exploration_due(self.home, {"rounds": rounds}, plan or {}, accepted)

    def test_exploration_due_rules(self):
        self.assertTrue(self.due([]))
        self.assertTrue(self.due(self.explored(2)))
        invalid = self.explored(3)
        for since in range(9):  # rounds since the newest exploration
            self.assertFalse(self.due(invalid + self.gated(since)), since)
            invalid = self.explored(3)
        self.assertTrue(self.due(invalid + self.gated(9)))  # every tenth round probes
        self.assertTrue(self.due(self.explored(3), accepted=True))
        proposed = self.explored(1, "proposed_unverified") + self.explored(2)
        self.assertTrue(self.due(proposed + self.gated(1)))
        self.assertFalse(self.due(proposed + self.explored(1) + self.gated(1)))  # newest three
        self.assertTrue(self.due(self.explored(3), {"workflow_sha256": "w" * 64}))
        self.assertTrue(self.due(self.explored(3), {"research_reference_sha256": "r" * 64}))
        broken = self.explored(3)
        (self.home / broken[-1]["exploration_report"]).unlink()
        with self.assertRaises(OSError):  # the caller then explores
            self.due(broken)


class ExplorationRoundTests(RoundCase):
    mode, explore = "adaptive", True

    def explored_round(self, report, prior):
        result = self.round(report, prior)
        return [name for name, _ in self.calls], result["rounds"][-1]

    def test_gated_round_records_reason_and_skips_the_task(self):
        prior = [explored(self.home, f"r{i}") for i in range(3)]
        tasks, record = self.explored_round(REJECTED, prior)
        self.assertNotIn("explore", tasks)
        self.assertFalse(record["accepted"])
        self.assertIsNone(record["exploration_report"])
        self.assertEqual(record["exploration_skipped"], "research_generation_invalid")

    def test_accepted_round_explores(self):
        prior = [explored(self.home, f"r{i}") for i in range(3)]
        report = review()
        tasks, record = self.explored_round(report, prior)
        self.assertEqual((record["accepted"], record["acceptance"]),
                         learningplan.acceptance_of(report))
        self.assertTrue(record["accepted"])
        self.assertIn("explore", tasks)
        self.assertIsNotNone(record["exploration_report"])
        self.assertNotIn("exploration_skipped", record)

    def test_explored_round_passes_newest_recorded_exploration_as_prior(self):
        prior = [explored(self.home, "r0", "proposed_unverified"), recorded(self.home, "r1")]
        tasks, record = self.explored_round(REJECTED, prior)
        args = next(args for name, args in self.calls if name == "explore")
        self.assertEqual(args[args.index("--prior") + 1],
                         str(self.home / prior[0]["exploration_report"]))
        self.assertIsNotNone(record["exploration_report"])

    def test_a_failing_exploration_check_explores(self):
        prior = [explored(self.home, f"r{i}") for i in range(3)]
        with mock.patch.object(learningplan, "exploration_due", side_effect=RuntimeError("kaputt")):
            tasks, record = self.explored_round(REJECTED, prior)
        self.assertIn("explore", tasks)
        self.assertNotIn("exploration_skipped", record)

    def test_acceptance_unchanged_by_the_move(self):
        prior = [explored(self.home, f"r{i}") for i in range(3)]
        # Decision 18: three review points fewer, 20 more planning steps.
        report = review({"Mathematik": 2}, {"Mathematik": 5},
                        planning={"examples": 663, "baseline": 600, "candidate": 620})
        tasks, record = self.explored_round(report, prior)
        self.assertEqual((record["accepted"], record["acceptance"]),
                         learningplan.acceptance_of(report))
        self.assertTrue(record["accepted"])
        self.assertIn("explore", tasks)


class PracticeDataTests(unittest.TestCase):
    def test_practice_generation_changes_only_train_rows(self):
        from ugin.studydata import rows

        def generation(practice):
            return {json.dumps(r, sort_keys=True, ensure_ascii=False): r
                    for r in rows(0, context=256, planning=(0, practice))}

        def held_out(found):
            return {k for k, r in found.items() if split_for(r["family"]) != "train"}

        plain, first, second = generation(0), generation(1), generation(2)
        self.assertEqual(held_out(plain), held_out(first))  # review and sealed rows unchanged
        self.assertEqual(held_out(plain), held_out(second))
        self.assertTrue(set(plain) <= set(first) and set(plain) <= set(second))
        added, renewed = set(first) - set(plain), set(second) - set(plain)
        for found, new in ((first, added), (second, renewed)):
            self.assertTrue(new)
            self.assertEqual({(found[k]["domain"], split_for(found[k]["family"])) for k in new},
                             {("Planung", "train")})
        self.assertFalse(added & renewed)  # each generation replaces the one before


if __name__ == "__main__":
    unittest.main()

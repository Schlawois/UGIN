"""Training repair of the stalled curriculum: real rounds (own seed, warmup,
cosine decay, epoch passes), best checkpoint, acceptance, level gate with
sealed confirmation, deficit focus and the owner's plan upgrade."""

import contextlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import roundmemo

from ugin import learningplan, topics
from ugin.trainservice import best, check_procedure

PROJECT = Path(__file__).resolve().parents[1]
TINY = {"width": 16, "layers": 1, "heads": 2, "context": 192, "expansion": 3,
        "checkpoint_blocks": False}
TORCH = importlib.util.find_spec("torch") is not None


def layers(passed=True, domains=learningplan.GATE_DOMAINS, first=0, n=16):
    """Review strata: every domain solved (passed) or only ``first`` items of
    the first domain."""
    hits = {d: n if passed else (first if i == 0 else 0) for i, d in enumerate(domains)}
    return {"validation": {"domains": {d: {"examples": n, "exact": k, "reachable": n,
                                           "reachable_exact": k} for d, k in hits.items()},
                           "reachable_share": 1.0, "types": {}}}


def report(candidate=10, baseline=5, nll=(1.0, 2.0), passed=False):
    def side(score, value):
        return {"exact": score, "examples": 96, "nll": value,
                "domains": {d: {"exact": 0, "examples": 16, "nll": value}
                            for d in learningplan.GATE_DOMAINS}}

    return {"candidate": side(candidate, nll[0]), "baseline": side(baseline, nll[1]),
            "strata": layers(passed, first=candidate),
            "baseline_strata": layers(False, first=baseline), "nll_gain": nll[1] - nll[0],
            "candidate_sha256": "c" * 64, "error_observations": {}, "scope": "test"}


@unittest.skipUnless(TORCH, "Torch trainer")
class SamplerAndScheduleTests(unittest.TestCase):
    def test_epoch_passes_cover_every_row_once_and_focus_half(self):
        from ugin.modeltrain import epoch_indices

        rows = [r for step in range(1, 11) for r in epoch_indices(7, step, 40, 4, 1)]
        self.assertEqual(sorted(rows), list(range(40)))
        self.assertNotEqual(rows, list(range(40)))
        self.assertEqual(epoch_indices(7, 3, 40, 4, 1), epoch_indices(7, 3, 40, 4, 1))
        self.assertNotEqual(epoch_indices(7, 1, 40, 4, 1), epoch_indices(8, 1, 40, 4, 1))
        focus = [30, 31, 32]
        drawn = [epoch_indices(7, step, 40, 4, 1, focus) for step in range(1, 4)]
        self.assertTrue(all(sum(r in focus for r in d[2:]) == 2 for d in drawn))
        self.assertEqual(sorted(r for d in drawn for r in d[2:]), sorted(focus * 2))
        self.assertEqual(sorted(r for d in drawn for r in d[:2]), sorted(
            epoch_indices(7, 1, 40, 6, 1)))  # the global stream continues seamlessly
        single = [epoch_indices(7, step, 40, 1, 1, focus)[0] for step in range(1, 7)]
        self.assertTrue(all(r in focus for r in single[0::2]))
        self.assertEqual(sorted(single[0::2]), focus)

    def test_warmup_then_cosine_to_ten_percent(self):
        from ugin.modeltrain import learning_rate

        rates = [learning_rate(1.0, s, 1000, 100, "cosine") for s in range(1, 1001)]
        self.assertAlmostEqual(rates[0], 0.01)
        self.assertEqual(rates[99], 1.0)
        self.assertAlmostEqual(rates[-1], 0.1)
        self.assertTrue(all(a >= b for a, b in zip(rates[99:], rates[100:])))
        self.assertEqual(learning_rate(1.0, 1000, 1000, 100), 1.0)  # constant
        self.assertEqual(learning_rate(1.0, 1, 10, 0), 1.0)
        self.assertLess(learning_rate(1.0, 1, 10, 0, "cosine"), 1.0)

    def test_epoch_run_resumes_exactly_with_exact_evaluation(self):
        import torch

        from ugin.modeldata import prepare
        from ugin.modeltrain import train

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, config = root / "data.sqlite", root / "config.json"
            prepare(PROJECT / "config/model/demo.jsonl", data, 128)
            config.write_text(json.dumps(TINY | {"context": 128}))

            def args(output, steps, resume=None):
                return SimpleNamespace(
                    data=str(data), config=None if resume else str(config),
                    output=str(output), device="cpu", precision="float32", steps=steps,
                    batch=3, accumulate=1, lr=0.003, warmup=1, seed=5, eval_every=2,
                    eval_limit=6, control_dir=None, focus_domain=None, microbatch=None,
                    checkpoint_seconds=0, resume=resume, initialize=None,
                    initialize_bundle=None, schedule="cosine", sampler="epoch",
                    eval_exact=True, train_eval=True)

            with contextlib.redirect_stdout(io.StringIO()):
                train(args(root / "straight", 4))  # the schedule spans all 4 steps
                train(args(root / "second", 4, str(root / "straight/step-000000002.pt")))
            a = torch.load(root / "straight/step-000000004.pt", weights_only=True)
            b = torch.load(root / "second/step-000000004.pt", weights_only=True)
            self.assertEqual(a["settings"]["schedule"], "cosine")
            self.assertEqual(a["settings"]["sampler"], "epoch")
            for name, value in a["model"].items():
                self.assertTrue(torch.allclose(b["model"][name], value, atol=1e-6), name)
            metrics = [json.loads(x) for x in
                       (root / "straight/metrics.jsonl").read_text().splitlines()]
            self.assertIsInstance(metrics[1]["validation"]["exact"], int)
            self.assertNotIn("train", metrics[1])
            self.assertGreater(metrics[3]["train"]["examples"], 6)  # whole train split
            self.assertAlmostEqual(metrics[3]["lr"], 0.0003)
            self.assertEqual(best(root / "straight-home"), (None, None))
            (root / "straight-home/attempts").mkdir(parents=True)
            shutil.move(root / "straight", root / "straight-home/attempts/a")
            checkpoint, record = best(root / "straight-home")
            top = max((m for m in metrics if "checkpoint" in m),
                      key=lambda m: (m["validation"]["exact"] + m.get("recall", {}).get("exact", 0),
                                     -m["validation"]["nll"], m["step"]))
            self.assertEqual(checkpoint.name, top["checkpoint"])
            self.assertEqual(record["step"], top["step"])


class ProcedureTests(unittest.TestCase):
    def test_procedure_values_are_bounded(self):
        self.assertEqual(check_procedure({"seed": 3, "eval_exact": True}),
                         {"seed": 3, "eval_exact": True})
        for bad in ({"seed": -1}, {"schedule": "step"}, {"eval_exact": 1},
                    {"warmup": True}, {"shell": "x"}, []):
            with self.assertRaises(ValueError):
                check_procedure(bad)

    @unittest.skipUnless(sys.platform == "linux", "Linux training service")
    def test_pilots_run_without_warmup_on_the_round_seed(self):
        from ugin import metastudy
        from ugin.modeldata import prepare

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data.sqlite"
            prepare(PROJECT / "config/model/demo.jsonl", data, 128)
            config = PROJECT / "config/model/smoke.json"
            plan = metastudy.initialize(root / "a", config, data, steps=50, warmup=0, seed=9)
            self.assertEqual(plan["procedure"], {"warmup": 0, "seed": 9})
            self.assertNotIn("procedure", metastudy.initialize(root / "b", config, data))
            with self.assertRaises(ValueError):
                metastudy.initialize(root / "c", config, data, steps=201)

    def test_round_procedure_has_its_own_seed(self):
        plan = {"schema": 2, "steps": 1500, "batch": 16, "device": "cuda"}
        a = learningplan.round_training(plan, Path("rounds/aa11"))
        b = learningplan.round_training(plan, Path("rounds/bb22"))
        self.assertNotEqual(a["procedure"]["seed"], b["procedure"]["seed"])
        self.assertEqual(a["procedure"]["warmup"], 100)
        self.assertEqual((a["batch"], a["eval_every"]), (16, 100))
        self.assertEqual(learningplan.round_training(dict(plan, steps=40), Path("x"))[
            "procedure"]["warmup"], 4)
        old = learningplan.round_training({"steps": 100, "device": "cpu"}, Path("x"))
        self.assertEqual((old["batch"], old["eval_every"], old["procedure"]), (2, 20, None))


class AcceptanceTests(unittest.TestCase):
    def test_best_checkpoint_counts_recall_like_the_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp) / "attempts" / "a"
            attempt.mkdir(parents=True)
            rows = [{"step": 100, "checkpoint": "early.pt", "recall": {"exact": 2},
                     "validation": {"exact": 10, "nll": 0.5}},
                    {"step": 200, "checkpoint": "late.pt", "recall": {"exact": 8},
                     "validation": {"exact": 9, "nll": 0.9}}]
            for row in rows:
                (attempt / row["checkpoint"]).write_bytes(b"checkpoint")
            (attempt / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
            self.assertEqual(best(Path(tmp))[1]["step"], 200)

    def test_acceptance_needs_more_solved_items_or_equal_with_nll_not_worse(self):
        self.assertTrue(learningplan.acceptance_of(report(10, 5))[0])
        self.assertFalse(learningplan.acceptance_of(report(4, 5, (0.1, 2.0)))[0])
        self.assertTrue(learningplan.acceptance_of(report(5, 5, (2.0, 2.0)))[0])
        accepted, info = learningplan.acceptance_of(report(5, 5, (2.1, 2.0)))
        self.assertFalse(accepted)
        self.assertEqual((info["score"], info["baseline_score"]), (5, 5))

    def test_clearly_more_planning_may_cost_five_points(self):
        def planning(candidate, baseline, solved, before):
            value = report(candidate, baseline, (2.1, 2.0))
            for side, exact in (("candidate", solved), ("baseline", before)):
                value[side]["domains"]["Planung"] = {"exact": exact, "examples": 16, "nll": 1.0}
            return value

        accepted, info = learningplan.acceptance_of(planning(5, 10, 9, 7))  # decision 18
        self.assertTrue(accepted)
        self.assertEqual(info["planning_gain"], 2)
        self.assertFalse(learningplan.acceptance_of(planning(4, 10, 10, 7))[0])  # six points
        self.assertFalse(learningplan.acceptance_of(planning(9, 10, 8, 7))[0])  # one item is noise

    def test_planning_counts_every_held_out_step_once_measured(self):
        def measured(candidate, solved):
            return report(candidate, 10, (2.1, 2.0)) | {
                "planning": {"examples": 663, "baseline": 600, "candidate": solved}}

        accepted, info = learningplan.acceptance_of(measured(5, 614))  # 2 % of 663: 14 steps
        self.assertTrue(accepted)
        self.assertEqual((info["planning_gain"], info["planning_needed"]), (14, 14))
        self.assertFalse(learningplan.acceptance_of(measured(5, 613))[0])
        self.assertFalse(learningplan.acceptance_of(measured(4, 640))[0])  # six points

    def test_previous_bundle_skips_rejections_and_history(self):
        home = Path("/h")
        rounds = [{"bundle": "r0.npz"}, {"bundle": "r1.npz", "accepted": True},
                  {"bundle": "r2.npz", "accepted": False}]
        state = {"rounds": rounds}
        self.assertEqual(learningplan.previous_bundle(home, state, {}), home / "r1.npz")
        upgraded = {"history_rounds": 3, "start": {"bundle": "starts/s.npz"}}
        self.assertEqual(learningplan.previous_bundle(home, state, upgraded),
                         home / "starts/s.npz")
        self.assertIsNone(learningplan.previous_bundle(home, state, dict(upgraded, start=None)))
        state["rounds"] = rounds + [{"bundle": "r3.npz", "accepted": True}]
        self.assertEqual(learningplan.previous_bundle(home, state, upgraded), home / "r3.npz")


class FocusTests(unittest.TestCase):
    def test_deficit_focus_rotates_on_ties_and_old_reports_use_nll(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            strata = layers(False, ("Logik", "Physik", "Sprache"))
            for name, hit in (("Logik", 16), ("Physik", 8), ("Sprache", 8)):
                strata["validation"]["domains"][name]["reachable_exact"] = hit
            state = {"rounds": [{"focus_domain": "Physik"}]}
            train = {"Logik", "Physik", "Sprache"}
            focus, reason = topics.next_focus(home, state, {"strata": strata}, train)
            self.assertEqual(focus, "Sprache")
            self.assertIn("8 von 16 falsch", reason)
            state["rounds"][0]["focus_domain"] = "Sprache"
            self.assertEqual(topics.next_focus(home, state, {"strata": strata}, train)[0],
                             "Physik")
            strata["validation"]["domains"]["Logik"]["reachable_exact"] = 0
            self.assertEqual(topics.next_focus(home, state, {"strata": strata}, train)[0],
                             "Logik")  # the largest deficit, no rotation
            old = {"candidate": {"domains": {"Logik": {"nll": 1.0}, "Physik": {"nll": 3.0}}}}
            self.assertEqual(topics.next_focus(home, state, old, train)[0], "Physik")
            solved = layers(True, ("Logik",))
            focus, reason = topics.next_focus(home, {}, {"strata": solved}, {"Logik"})
            self.assertIsNone(focus)
            topics.wish(home, "Logik")  # owner wishes still win
            self.assertEqual(topics.next_focus(home, state, {"strata": strata}, train)[0],
                             "Logik")


@unittest.skipUnless(sys.platform == "linux", "Linux learning supervisor")
class LevelGateTests(unittest.TestCase):
    """One supervisor round with stubbed tasks: acceptance, gate and the
    sealed confirmation decide the level."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "config.json").write_text(json.dumps(TINY))
        self.home = self.root / "learning"
        learningplan.initialize(self.home, rounds=1, steps=1, max_level=2,
                                config=self.root / "config.json", strategy_mode="adaptive")

    def tearDown(self):
        self.temp.cleanup()

    def round(self, review, sealed_passed, planning_sealed=None):
        folder = self.home / "rounds" / "r"
        folder.mkdir(parents=True)
        (folder / "data.sqlite").write_bytes(b"placeholder")
        learningplan.write(folder / "round.json", {
            "level": 0, "lr": 0.001, "data_sha256": learningplan.digest(folder / "data.sqlite"),
            "review_limit": 96})
        learningplan.command(self.home, "run")
        calls = []

        def task(name, args, *rest, **kwargs):
            args = [str(a) for a in args]
            calls.append(name)
            output = Path(args[args.index("--output") + 1])
            if name == "lesson-review":
                learningplan.write(output, review)
            elif name == "export":
                output.write_bytes(b"bundle")
            elif name == "evaluate" and "--domain" in args:
                self.assertEqual(args[args.index("--split") + 1], "sealed")
                self.assertEqual(args[args.index("--domain") + 1], "Planung")
                self.assertIn("--device", args)  # every sealed planning row: not on the CPU
                learningplan.write(output, planning_sealed)
            elif name == "evaluate":
                self.assertEqual(args[args.index("--split") + 1], "sealed")
                self.assertIn("--balanced", args)
                self.assertIn("--device", args)  # the level's confirmation: not on the CPU
                learningplan.write(output, {"strata": layers(sealed_passed)["validation"]})

        with (
            mock.patch.object(learningplan, "prepare_round", return_value=folder),
            mock.patch.object(learningplan, "train_command"),
            mock.patch.object(learningplan, "run_training", return_value={"state": "completed"}),
            mock.patch.object(learningplan, "latest", return_value=(1, self.root / "c.pt")),
            mock.patch.object(learningplan, "best_checkpoint", return_value=(None, None)),
            mock.patch.object(learningplan, "bounded_task", side_effect=task),
            mock.patch.object(learningplan, "remember"),
        ):
            result = learningplan.run(self.home, max_seconds=60)
        return result, calls

    def test_level_rises_only_after_the_sealed_confirmation(self):
        result, calls = self.round(report(96, 5, passed=True), True)
        self.assertEqual(calls, ["calibrate", "lesson-review", "export", "evaluate"])
        self.assertEqual(result["level"], 1)
        record = result["rounds"][0]
        self.assertTrue(record["accepted"] and record["gate"] and record["sealed_gate"])

    def test_every_planning_step_solved_is_checked_on_sealed_chains(self):
        state = learningplan.read(self.home / "state.json")
        learningplan.write(self.home / "state.json", state | {"planning_practice": 2})
        review = report(96, 5) | {"planning": {"examples": 10, "baseline": 8, "candidate": 10}}
        result, calls = self.round(review, False, {"exact": 20, "examples": 20})
        self.assertEqual(calls, ["calibrate", "lesson-review", "export", "evaluate"])
        # Harder chains replace the practice of the stage before.
        self.assertEqual((result.get("planning_stage"), result.get("planning_practice")), (1, 0))
        mastery = result["rounds"][0]["planning_mastery"]
        self.assertEqual((mastery["validation"], mastery["sealed"], mastery["outcome"]),
                         ([10, 10], [20, 20], "harder"))

    def test_gaps_on_sealed_chains_bring_new_practice_chains(self):
        review = report(96, 5) | {"planning": {"examples": 10, "baseline": 8, "candidate": 10}}
        result, _ = self.round(review, False, {"exact": 19, "examples": 20})
        self.assertEqual((result.get("planning_stage"), result.get("planning_practice")), (None, 1))
        self.assertEqual(result["rounds"][0]["planning_mastery"]["outcome"], "practice")

    def test_a_failed_planning_check_keeps_the_accepted_round(self):
        review = report(96, 5) | {"planning": {"examples": 10, "baseline": 8, "candidate": 10}}
        with mock.patch.object(learningplan, "planning_stage", side_effect=RuntimeError("kaputt")):
            result, _ = self.round(review, False)
        record = result["rounds"][0]
        self.assertTrue(record["accepted"])
        self.assertEqual(record["planning_mastery"], {"error": "RuntimeError: kaputt"})

    def test_the_check_changes_nothing_before_its_round_is_recorded(self):
        def task(name, args, *rest, **kwargs):
            learningplan.write(Path(args[args.index("--output") + 1]), {"exact": 19, "examples": 20})

        state = {"planning_stage": 0}
        review_dir = self.home / "rounds" / "r" / "review"
        review_dir.mkdir(parents=True)
        with mock.patch.object(learningplan, "bounded_task", side_effect=task):
            found = learningplan.planning_stage(
                self.home, state, {"planning": {"examples": 10, "candidate": 10}}, "c.pt",
                "data.sqlite", review_dir, 0, "cuda")
        self.assertEqual((found["outcome"], state), ("practice", {"planning_stage": 0}))

    def test_no_sealed_check_before_every_planning_step_is_solved(self):
        review = report(96, 5) | {"planning": {"examples": 10, "baseline": 8, "candidate": 9}}
        result, calls = self.round(review, False)
        self.assertEqual(calls, ["calibrate", "lesson-review", "export"])
        self.assertNotIn("planning_mastery", result["rounds"][0])

    def test_the_next_round_learns_the_chains_of_its_planning_stage(self):
        state = learningplan.read(self.home / "state.json") | {
            "planning_stage": 1, "planning_practice": 2}
        folder = self.home / "rounds" / "x"
        folder.mkdir(parents=True)
        with (
            mock.patch("ugin.studydata.rows", return_value=[]) as rows,
            mock.patch("ugin.learningflows.research_rows", return_value=([], [])),
            mock.patch("ugin.modeldata.prepare"),
        ):
            learningplan.round_data(self.home, state, learningplan.plan_at(self.home), folder)
        self.assertEqual(rows.call_args.kwargs["planning"], (1, 2))

    def test_a_failing_expert_never_stops_the_core(self):
        state = learningplan.read(self.home / "state.json")
        learningplan.write(self.home / "state.json", state | {"expert_due": True})
        with mock.patch.object(learningplan, "expert_round", side_effect=RuntimeError("kaputt")):
            result, calls = self.round(report(96, 5, passed=True), True)
        self.assertEqual(len(result["rounds"]), 1)
        self.assertEqual((result["expert_turn"], result["expert_due"]), (1, False))
        self.assertEqual(result["expert_error"], "RuntimeError: kaputt")

    def test_failed_sealed_confirmation_keeps_the_level(self):
        result, _ = self.round(report(96, 5, passed=True), False)
        self.assertEqual(result["level"], 0)
        self.assertFalse(result["rounds"][0]["sealed_gate"])

    def test_rejected_candidate_is_recorded_and_not_continued(self):
        result, calls = self.round(report(3, 5), True)
        self.assertEqual(calls, ["calibrate", "lesson-review", "export"])
        record = result["rounds"][0]
        self.assertFalse(record["accepted"])
        self.assertEqual(record["acceptance"]["baseline_score"], 5)
        self.assertIsNone(learningplan.previous_bundle(
            self.home, result, learningplan.plan_at(self.home)))


@unittest.skipUnless(TORCH, "Torch trainer")
class PlanningReviewTests(unittest.TestCase):
    def test_review_and_evaluate_count_every_held_out_planning_step(self):
        from ugin import lessonworker
        from ugin.modeldata import prepare, split_for
        from ugin.modeltrain import run_command, train
        from ugin.studydata import rows

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            planning = [r for r in rows(0, context=256) if r["domain"] == "Planung"][:300]
            held = sum(split_for(r["family"]) == "validation" for r in planning)
            source, data, config = root / "source.jsonl", root / "data.sqlite", root / "config.json"
            source.write_text((PROJECT / "config/model/demo.jsonl").read_text() + "".join(
                json.dumps(r, ensure_ascii=False) + "\n" for r in planning))
            prepare(source, data, 256)
            config.write_text(json.dumps(TINY | {"context": 256}))
            with contextlib.redirect_stdout(io.StringIO()):
                train(SimpleNamespace(
                    data=str(data), config=str(config), output=str(root / "run"), device="cpu",
                    precision="float32", steps=2, batch=2, accumulate=1, lr=0.01, warmup=1,
                    seed=5, eval_every=2, eval_limit=4, control_dir=None, focus_domain=None,
                    microbatch=None, checkpoint_seconds=0, resume=None, initialize=None,
                    initialize_bundle=None))
                checkpoint = root / "run/step-000000002.pt"
                result = lessonworker.review(checkpoint, data, root / "review.json")
                run_command(SimpleNamespace(
                    command="evaluate", checkpoint=str(checkpoint), device="cpu", data=str(data),
                    split="validation", limit=128, output=str(root / "planning.json"),
                    balanced=False, audit=False, domain="Planung"))
            self.assertGreater(held, 16)
            self.assertEqual(result["planning"]["examples"], held)
            self.assertEqual({type(result["planning"][s]) for s in ("baseline", "candidate")}, {int})
            found = json.loads((root / "planning.json").read_text())
            self.assertEqual((found["examples"], found["domain"]), (held, "Planung"))


@unittest.skipUnless(TORCH, "Torch trainer")
class ExactHitsTests(unittest.TestCase):
    def test_one_pass_counts_exactly_what_generation_answers(self):
        import torch

        from ugin.modelcore import BOS, EOS, PAD
        from ugin.modeldata import Dataset, prepare
        from ugin.modeltrain import evaluate, exact_hits

        class Oracle(torch.nn.Module):
            """Causal stub: continues whichever known token sequence the input starts with."""

            def generate(self, tokens, max_new=128):
                """Greedy decoding by full recomputation (Model.generate without its KV cache)."""
                values = list(tokens)
                for _ in range(min(max_new, self.config.context - len(values) + 1)):
                    logits = self(torch.tensor([values]))[0, -1].float()
                    logits[BOS], logits[PAD] = -torch.inf, -torch.inf
                    values.append(int(logits.argmax()))
                    if values[-1] == EOS:
                        break
                return values[len(tokens) :]

            def __init__(self, known):
                super().__init__()
                self.embedding, self.config, self.known = torch.nn.Embedding(259, 1), SimpleNamespace(context=192), known

            def forward(self, x):
                logits = torch.zeros(*x.shape, 259)
                for b, row in enumerate(x.tolist()):
                    for t in range(len(row)):
                        follow = [s[t + 1] for s in self.known if len(s) > t + 1 and s[: t + 1] == row[: t + 1]]
                        logits[b, t, follow[0] if follow else 65] = 1.0
                return logits

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data.sqlite"
            prepare(PROJECT / "config/model/demo.jsonl", data, 192)
            dataset = Dataset(data, "train", 192)
            rows = list(range(0, len(dataset), 3))
            known = [dataset[i][0] + dataset[i][1][-1:] for i in rows]
            for sequence in known[1::2]:  # every other answer learned with a wrong last byte
                sequence[-2] ^= 1
            model = Oracle(known)
            report = evaluate(model, dataset, len(rows), exact=True, indices=rows)
            # The baseline is real greedy generation, row by row.
            answers = [list(dataset[i][2]["answer"].encode()) + [EOS] for i in rows]
            generated = [model.generate(dataset[i][2]["prefix"], len(a)) for i, a in zip(rows, answers)]
            hits = sum(g == a for g, a in zip(generated, answers))
            self.assertEqual(exact_hits(model, dataset, rows), hits)
            self.assertEqual(report["exact"], hits)
            self.assertEqual(hits, len(known[0::2]))
            misses = [bytes(t for t in g if t < 256).decode("utf-8", errors="replace")
                      for g, a in zip(generated, answers) if g != a]
            self.assertEqual([f["generated"] for f in report["failures"]], misses)


@unittest.skipUnless(sys.platform == "linux" and TORCH, "Integrated Linux supervisor")
class UpgradeTests(unittest.TestCase):
    def setUp(self):
        roundmemo.enable(self)

    def test_upgrade_measures_starts_and_keeps_the_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(TINY))
            home = root / "learning"
            learningplan.initialize(home, rounds=1, steps=1, config=root / "config.json",
                                    strategy_mode="adaptive")
            learningplan.command(home, "run")
            # One step beats random weights only by luck: the verdict is fixed.
            verdict = True, {"score": 1, "baseline_score": 0, "nll": 0.0, "baseline_nll": 0.0}
            with mock.patch.object(learningplan, "acceptance_of", return_value=verdict):
                done = learningplan.run(home, max_seconds=600)
            self.assertEqual(len(done["rounds"]), 1)
            old = learningplan.plan_at(home)
            schema1 = {k: v for k, v in old.items() if k != "batch"} | {"schema": 1}
            learningplan.save_plan(home, schema1)
            state = learningplan.read(home / "state.json")
            state["current"] = "rounds/pending"
            learningplan.write(home / "state.json", state)
            snapshots = set((home / "plans").iterdir())
            with contextlib.redirect_stderr(io.StringIO()):
                result = learningplan.upgrade(home, steps=2, batch=2, max_seconds=600)
            plan = learningplan.plan_at(home)
            self.assertEqual((plan["schema"], plan["steps"], plan["batch"]), (2, 2, 2))
            self.assertEqual(plan["history_rounds"], 1)
            self.assertTrue(snapshots < set((home / "plans").iterdir()))
            measured = result["measurement"]
            self.assertEqual(set(measured["candidates"]), {"live", "fresh"})
            self.assertEqual(plan["start"]["choice"], measured["winner"])
            state = learningplan.read(home / "state.json")
            self.assertEqual(state["rounds"], done["rounds"])
            self.assertIsNone(state["current"])
            self.assertEqual(state["set_aside"], ["rounds/pending"])
            self.assertEqual(learningplan.previous_bundle(home, state, plan),
                             home / plan["start"]["bundle"])
            with self.assertRaises(ValueError):
                learningplan.upgrade(home, start="fresh")
            (home / plan["start"]["bundle"]).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                learningplan.plan_at(home)


if __name__ == "__main__":
    unittest.main()

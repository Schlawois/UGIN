import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ugin.common import Denied
from ugin.corpus import Corpus, builtin_corpus, training_sample
from ugin.store import Store
from ugin.textbrain import Architecture, TextBrain
from ugin.worldlab import (
    Settings,
    WorldLab,
    adapt_settings,
    choose_action,
    evaluate_worlds,
    state_prediction,
)
from ugin.worlds import (
    ACTIONS,
    describe,
    generate,
    neighbours,
    solve,
    step,
    success,
    suite,
    training_examples,
)


class PhysicsTests(unittest.TestCase):
    def test_generated_worlds_reproducible_connected_solvable(self):
        for size in (3, 4, 6, 9, 12):
            for seed in range(5):
                w = generate(size, seed, 7)
                self.assertEqual(w, generate(size, seed, 7))
                seen, todo = {0}, [0]
                while todo:
                    for p in neighbours(w, todo.pop(), True):
                        if p not in seen:
                            seen.add(p)
                            todo.append(p)
                self.assertEqual(len(seen), size**2)
                state = (0, 0, 0)
                for action in solve(w):
                    state = step(w, state, action)
                self.assertTrue(success(w, state))

    def test_key_reachable_before_door(self):
        for seed in range(30):
            w = generate(5, seed)
            seen, todo = {0}, [0]
            while todo:
                for p in neighbours(w, todo.pop()):
                    if p not in seen:
                        seen.add(p)
                        todo.append(p)
            self.assertIn(w.key, seen)
            self.assertEqual(step(w, (w.key, 0, 0), "T"), (w.key, 1, 0))
            self.assertEqual(step(w, (w.door[0], 0, 0), "O"), (w.door[0], 0, 0))
            self.assertEqual(step(w, (w.door[0], 1, 0), "O"), (w.door[0], 1, 1))

    def test_success_requires_all_requested_goals(self):
        w = generate(3, 7, 7)
        self.assertFalse(success(w, (w.goal, 1, 0)))
        self.assertFalse(success(w, (0, 1, 1)))
        self.assertTrue(success(w, (w.goal, 1, 1)))

    def test_splits_follow_entire_topology(self):
        groups = {s: suite(3, s, 6, 17, 32) for s in ("train", "validation", "sealed")}
        for split, worlds in groups.items():
            self.assertTrue(all(w.split == split for w in worlds))
            for other, others in groups.items():
                if other != split:
                    self.assertFalse(
                        {w.family for w in worlds} & {w.family for w in others}
                    )
        w = groups["train"][0]
        changed = replace(w, goal=(w.goal + 1) % 9, task=7)
        self.assertEqual(w.family, changed.family)
        self.assertEqual(w.split, changed.split)

    def test_teacher_rejects_test_worlds_and_conjunctions(self):
        for split in ("validation", "sealed"):
            with self.assertRaises(Denied):
                training_examples(suite(3, split, 2, 4))
        worlds = suite(3, "train", 2, 4)
        with self.assertRaises(Denied):
            training_examples([replace(worlds[0], task=7)])
        rows = training_examples(worlds)
        self.assertTrue(rows)
        self.assertTrue(all(e.split == "train" for e in rows))
        self.assertTrue(any(" nach " in e.question for e in rows))

    def test_invalid_inputs_and_cancellation(self):
        for size in (True, 2, 13, -1):
            with self.assertRaises(Denied):
                generate(size, 0)
        w = generate(3, 0)
        for action in ("upload", "", None):
            with self.assertRaises(Denied):
                step(w, (0, 0, 0), action)
        with self.assertRaises(Denied):
            suite(3, "train", 2, 4, should_stop=lambda: True)
        self.assertNotIn("solution", describe(w, (0, 0, 0)))

    def test_world_training_has_world_examples_and_replay_every_batch(self):
        rows = training_examples(suite(3, "train", 2, 4))
        corpus = Corpus(builtin_corpus().examples + rows)
        rng = np.random.default_rng(42)
        for _ in range(10):
            batch = training_sample(
                corpus, rng, focus_domain="Forschung", focus_family="world-v1:"
            )
            self.assertEqual(sum(e.family.startswith("world-v1:") for e in batch), 2)
            self.assertTrue(all(e.split == "train" for e in batch))

    def test_malformed_maps_and_doors_fail_closed(self):
        w = generate(3, 42)
        for changed in (
            replace(w, masks=None),
            replace(w, door=()),
            replace(w, door=(0,)),
            replace(w, door=None),
        ):
            with self.assertRaises(Denied):
                changed.validate()


class EvaluationTests(unittest.TestCase):
    def model(self, prediction="0,0,0"):
        model = Mock()
        model.arch.context = 256

        def forward(tokens, domains):
            values = np.zeros((1, tokens.shape[1], 259))
            values[0, -1, ord("E")] = 10
            return values

        model.forward.side_effect = forward
        model.generate.return_value = prediction
        return model

    def test_claimed_pass_cannot_replace_physics(self):
        model = self.model('{"passed":true}')
        worlds = [generate(3, i, 4) for i in range(4)]
        with patch("ugin.worlds.solve", side_effect=AssertionError("oracle used")):
            result = evaluate_worlds(model, worlds, "policy", 4)
        self.assertTrue(result["complete"])
        self.assertEqual(result["solved"], 0)
        self.assertEqual(result["prediction_accuracy"], 0)

    def test_policy_uses_no_reference_transition(self):
        with patch("ugin.worldlab.step", side_effect=AssertionError("physics used")):
            action, predicted = choose_action(self.model(), generate(3, 0), (0, 0, 0))
        self.assertEqual(action, "E")
        self.assertEqual(predicted, (0, 0, 0))

    def test_prediction_bounds_and_context(self):
        w = generate(3, 0)
        self.assertIsNone(
            state_prediction(self.model("999,0,0"), w, (0, 0, 0), "E", lambda: False)
        )
        model = self.model()
        model.arch.context = 16
        with self.assertRaises(Denied):
            choose_action(model, w, (0, 0, 0))

    def test_interrupted_is_incomplete(self):
        result = evaluate_worlds(
            self.model(), [generate(3, 0)], "policy", 4, lambda: True
        )
        self.assertFalse(result["complete"])
        self.assertEqual(result["completed"], 0)

    def test_lookahead_queries_two_learned_states(self):
        model = self.model()
        action, _ = choose_action(model, generate(3, 0), (0, 0, 0), "lookahead")
        self.assertIn(action, ACTIONS)
        self.assertEqual(model.generate.call_count, 2)


class CurriculumTests(unittest.TestCase):
    def test_adaptation_requires_enough_complete_matching_trials(self):
        settings = Settings(auto=True)
        row = {"size": 3, "max_steps": 32, "cases": 4, "solved": 4, "complete": True}
        self.assertEqual(adapt_settings(settings, [row]).size, 3)
        self.assertEqual(adapt_settings(settings, [row, row]).size, 4)
        self.assertEqual(
            adapt_settings(settings, [dict(row, complete=False)] * 3).size, 3
        )
        self.assertEqual(adapt_settings(settings, [dict(row, max_steps=8)] * 3).size, 3)
        self.assertEqual(
            adapt_settings(replace(settings, max_size=3), [row, row]).size, 3
        )
        self.assertEqual(adapt_settings(Settings(), [row, row]).size, 3)

    def test_default_three_case_batches_can_adapt(self):
        row = {"size": 3, "max_steps": 32, "cases": 3, "solved": 3, "complete": True}
        self.assertEqual(adapt_settings(Settings(auto=True), [row] * 3).size, 4)
        bad = dict(row, size=4, solved=0)
        self.assertEqual(adapt_settings(Settings(size=4, auto=True), [bad] * 3).size, 3)

    def test_settings_validate_budgets_and_types(self):
        for values in (
            {"size": 100},
            {"updates": True},
            {"cycles": 11},
            {"variants": ["oracle"]},
            {"seconds": 999},
            {"from_zero": 1},
            {"hack": True},
            {"variants": [{}]},
        ):
            with self.assertRaises(Denied):
                Settings.load(values)
        self.assertEqual(Settings.load({"variants": ["policy"]}).variants, ("policy",))


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.store = Store(root / "state.sqlite")
        brain = TextBrain(Architecture(8, 2, 1, 128))
        brain.corpus = builtin_corpus()
        self.learner = SimpleNamespace(
            root=root,
            store=self.store,
            brain=brain,
            lock=threading.RLock(),
            thread=None,
            stop_event=threading.Event(),
            pause_event=threading.Event(),
            recovery_required=False,
            diagnose=Mock(),
        )
        self.learner.interrupted = self.learner.stop_event.is_set
        self.learner.stop = self.learner.stop_event.set
        self.lab = WorldLab(self.learner)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def save(self):
        self.lab.candidate_source = self.lab.source_signature()
        candidate = self.learner.brain.clone()
        candidate.steps += 1
        self.lab.save_candidate(candidate, "policy")
        return candidate

    def test_checkpoint_resume_preserves_weights_and_corpus(self):
        candidate = self.save()
        self.lab.resume()
        self.assertEqual(self.lab.candidate.encode(), candidate.encode())
        self.assertEqual(
            self.lab.candidate.corpus.split_digest("train"),
            candidate.corpus.split_digest("train"),
        )
        self.assertEqual(self.learner.brain.steps, 0)

    def test_changed_main_model_rejects_old_candidate(self):
        self.save()
        self.learner.brain.steps += 1
        with self.assertRaises(Denied):
            self.lab.resume()

    def test_corrupted_checkpoint_rejected(self):
        self.save()
        path = next(self.lab.root.glob("*.npz"))
        path.write_bytes(b"corrupted")
        with self.assertRaises(Denied):
            self.lab.resume()
        self.assertIsNone(self.lab.candidate)

    def test_reset_archives_pointer_and_keeps_active_model(self):
        self.save()
        before = self.learner.brain.encode()
        self.lab.reset()
        self.assertFalse((self.lab.root / "candidate.json").exists())
        self.assertTrue((self.lab.root / "previous.json").exists())
        self.assertEqual(before, self.learner.brain.encode())

    def test_preview_rejects_host_actions(self):
        self.lab.new_world(42)
        with self.assertRaises(Denied):
            self.lab.act("upload")
        self.assertEqual(self.lab.preview_steps, 0)

    def test_configuration_persists_and_recovery_blocks_training(self):
        self.lab.configure({"size": 4, "max_size": 5, "cycles": 2})
        self.assertEqual(WorldLab(self.learner).settings.size, 4)
        self.learner.recovery_required = True
        with self.assertRaises(Denied):
            self.lab.campaign()

    def test_controller_trains_copy_and_only_then_audits_sealed(self):
        self.lab.configure(
            {
                "train_worlds": 2,
                "test_worlds": 2,
                "max_steps": 8,
                "updates": 1,
                "seconds": 10,
                "variants": ["policy"],
            }
        )
        original = self.learner.brain.encode()
        calls = []

        def evaluate(model, worlds, mode, max_steps, stop, **kwargs):
            calls.append(worlds[0].split)
            return {
                "planned": len(worlds),
                "completed": len(worlds),
                "solved": 0,
                "success_rate": 0.0,
                "complete": True,
                "prediction_accuracy": 0.0,
                "predictions": 0,
                "episodes": [],
            }

        with patch("ugin.worldlab.evaluate_worlds", side_effect=evaluate):
            report = self.lab.run()
        self.assertEqual(original, self.learner.brain.encode())
        self.assertEqual(calls[-1], "sealed")
        self.assertTrue(all(split in ("validation", "train") for split in calls[:-1]))
        self.assertEqual(report["selected_variant"], "policy")
        self.assertFalse(report["active_model_changed"])
        self.assertEqual(self.lab.candidate.steps, 1)
        self.assertTrue((self.lab.root / "report.json").exists())


if __name__ == "__main__":
    unittest.main()

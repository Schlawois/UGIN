"""Mechaniktests mit expliziten Testdoubles; kein Intelligenznachweis."""

import copy
import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ugin.common import Denied
from ugin.episodes import EpisodeMemory
from ugin.planning import SearchLimits, search
from ugin.store import Store
from ugin.textbrain import Architecture, TextBrain
from ugin.textlearning import TextCheckpoints
from ugin.corpus import builtin_corpus
from ugin.transfer import multiworld_gain_allowed, retention_allowed, transfer, world_gain_allowed
from ugin.worldlab import Settings, WorldLab
from ugin.worlds import solve, step, suite, generate


def metric():
    return {
        "corpus_digest": "fixed-data",
        "nll": 1.0,
        "accuracy": 0.6,
        "exact_accuracy": 0.5,
        "domain_details": {
            "Mathematik": {"nll": 1.0, "anchor_nll": 1.0},
            "Sprache": {"nll": 1.0, "anchor_nll": 1.0},
        },
    }


def score(solved=0, complete=True):
    return {
        "planned": 2,
        "completed": 2,
        "solved": solved,
        "complete": complete,
        "success_rate": solved / 2,
    }


class PlanningTests(unittest.TestCase):
    def test_deeper_search_finds_delayed_gain(self):
        # A looks locally better; B->C reaches the higher value.
        edges = {(0, "A"): 1, (0, "B"): 2, (2, "C"): 3}
        rank = lambda state: ["A", "B"] if state == 0 else ["C"]
        predict = lambda state, action: edges.get((state, action))
        value = lambda state: {0: 0, 1: 1, 2: 0, 3: 3}[state]
        shallow = search(0, rank, predict, value, SearchLimits(1, 2, 8))
        deep = search(0, rank, predict, value, SearchLimits(3, 2, 8))
        self.assertEqual(shallow[0], "A")
        self.assertEqual(deep[0], "B")
        self.assertEqual(deep[1], 2)
        self.assertEqual(deep[2]["path"], "BC")

    def test_prediction_budget_and_cycles(self):
        calls = []

        def predict(state, action):
            calls.append((state, action))
            return state + 1

        result = search(0, lambda _: ["A", "B"], predict, float, SearchLimits(8, 4, 3))
        self.assertLessEqual(len(calls), 3)
        self.assertEqual(result[2]["nodes"], len(calls))
        cycle = search(0, lambda _: ["A"], lambda *_: 0, float, SearchLimits())
        self.assertTrue(cycle[2]["fallback"])

    def test_cancellation_performs_no_prediction(self):
        def forbidden(*_):
            raise AssertionError("Vorhersage nach Stopp")

        result = search(
            0, forbidden, forbidden, float, SearchLimits(), stop=lambda: True
        )
        self.assertIsNone(result[0])
        self.assertEqual(result[2]["nodes"], 0)

    def test_episode_memory_discourages_repeated_actions(self):
        action, _, _ = search(
            0,
            lambda _: ["A", "B"],
            lambda state, _: state,
            float,
            SearchLimits(),
            visits={(0, "A"): 4},
        )
        self.assertEqual(action, "B")

    def test_settings_reject_oversized_plans(self):
        for config in (
            {"plan_depth": 9},
            {"plan_width": True},
            {"plan_nodes": 0},
            {"preview_mode": "shell"},
        ):
            with self.assertRaises(Denied):
                Settings.load(config)
        self.assertIn("planner", Settings.load({"variants": ["planner"]}).variants)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / "memory.sqlite")
        self.memory = EpisodeMemory(self.store)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def trajectory(self, w):
        state = (0, 0, 0)
        rows = []
        for action in solve(w):
            after = step(w, state, action)
            rows.append({"before": state, "action": action, "after": after})
            state = after
        return rows

    def test_only_train_episodes_become_reference_checked_replay(self):
        for split in ("train", "validation", "sealed"):
            w = suite(3, split, 2, 19)[0]
            self.memory.record(w, self.trajectory(w), "test-model", "success")
        replay = self.memory.replay_examples()
        self.assertTrue(replay)
        self.assertTrue(all(e.split == "train" for e in replay))
        self.assertEqual(sum(self.memory.summary()["episodes"].values()), 3)
        self.assertFalse(self.memory.summary()["inference_retrieval"])

    def test_false_transition_and_status_are_rejected(self):
        w = suite(3, "train", 2, 19)[0]
        rows = self.trajectory(w)
        damaged = copy.deepcopy(rows)
        damaged[0]["after"] = (100, 0, 0)
        with self.assertRaises(Denied):
            self.memory.record(w, damaged, "model", "success")
        with self.assertRaises(Denied):
            self.memory.record(w, rows, "model", "step_limit")

    def test_reopened_memory_preserves_experiences(self):
        w = suite(3, "train", 2, 19)[0]
        self.memory.record(w, self.trajectory(w), "model", "success")
        ids = [e.id for e in self.memory.replay_examples()]
        self.store.close()
        self.store = Store(Path(self.tmp.name) / "memory.sqlite")
        self.memory = EpisodeMemory(self.store)
        self.assertEqual(ids, [e.id for e in self.memory.replay_examples()])

    def test_compound_goals_are_not_replay_teaching(self):
        w = replace(suite(3, "train", 2, 19)[0], task=7)
        self.memory.record(w, self.trajectory(w), "owner-preview", "success")
        self.assertEqual(self.memory.replay_examples(), [])

    def test_tampered_split_cannot_restore_validation_as_train(self):
        w = suite(3, "validation", 2, 19)[0]
        self.memory.record(w, self.trajectory(w), "model", "success")
        self.store.execute("UPDATE world_episodes SET split='train'")
        with self.assertRaises(Denied):
            self.memory.replay_examples()

    def test_tampered_replay_transition_is_recomputed(self):
        w = suite(3, "train", 2, 19)[0]
        eid = self.memory.record(w, self.trajectory(w), "model", "success")
        payload = json.loads(
            self.store.execute(
                "SELECT payload FROM world_episodes WHERE id=?", (eid,)
            ).fetchone()[0]
        )
        payload["transitions"][0]["after"] = [100, 0, 0]
        self.store.execute(
            "UPDATE world_episodes SET payload=? WHERE id=?", (json.dumps(payload), eid)
        )
        with self.assertRaises(Denied):
            self.memory.replay_examples()

    def test_incomplete_episodes_are_not_saved(self):
        w = generate(3, 42)
        self.assertIsNone(self.memory.record(w, [], "model", "interrupted"))
        self.assertEqual(self.memory.summary()["episodes"], {})

    def test_storage_is_bounded(self):
        w = suite(3, "train", 2, 19)[0]
        rows = self.trajectory(w)
        for _ in range(135):
            self.memory.record(w, rows, "model", "success")
        self.assertEqual(self.memory.summary()["episodes"]["train"], 128)


class GateTests(unittest.TestCase):
    def test_retention_rejects_forgetting_data_changes_and_nan(self):
        before = metric()
        self.assertTrue(retention_allowed(before, copy.deepcopy(before)))
        for kind in (
            "data",
            "loss",
            "accuracy",
            "exact",
            "domain",
            "anchor",
            "missing",
            "nan",
        ):
            after = copy.deepcopy(before)
            if kind == "data":
                after["corpus_digest"] = "other"
            elif kind == "loss":
                after["nll"] = 1.2
            elif kind == "accuracy":
                after["accuracy"] = 0.5
            elif kind == "exact":
                after["exact_accuracy"] = 0.4
            elif kind == "domain":
                after["domain_details"]["Sprache"]["nll"] = 1.5
            elif kind == "anchor":
                after["domain_details"]["Sprache"]["anchor_nll"] = 1.5
            elif kind == "missing":
                del after["domain_details"]["Sprache"]
            else:
                after["nll"] = float("nan")
            self.assertFalse(retention_allowed(before, after), kind)

    def test_multiworld_gate_rejects_tradeoffs_and_malformed_scores(self):
        before = {"maze": [score(1), score(0)], "switch": [score(1), score(0)]}
        after = {"maze": [score(2), score(1)], "switch": [score(1), score(0)]}
        self.assertTrue(multiworld_gain_allowed(before, after))
        for key, value in (("solved",0), ("solved",True), ("completed",1), ("complete",False), ("planned",float('nan'))):
            bad=copy.deepcopy(after)
            bad["switch"][0][key]=value
            self.assertFalse(multiworld_gain_allowed(before,bad))
        bad=copy.deepcopy(after);del bad['switch']
        self.assertFalse(multiworld_gain_allowed(before,bad))
        self.assertFalse(multiworld_gain_allowed(before,before))

    def test_world_gate_requires_real_gain_in_both_complete_groups(self):
        before = [score(), score()]
        self.assertFalse(world_gain_allowed(before, before))
        self.assertFalse(world_gain_allowed(before, [score(1), score()]))
        self.assertTrue(world_gain_allowed(before, [score(1), score(1)]))
        self.assertFalse(world_gain_allowed(before, [score(1, False), score(1)]))
        self.assertFalse(world_gain_allowed([score(2), score()], [score(1), score(2)]))


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.store = Store(root / "memory.sqlite")
        brain = TextBrain(Architecture(8, 2, 1, 128))
        brain.corpus = builtin_corpus()
        self.cp = TextCheckpoints(root / "checkpoints")
        self.cp.save(brain, {})
        stop = threading.Event()
        self.learner = SimpleNamespace(
            root=root,
            store=self.store,
            brain=brain,
            lock=threading.RLock(),
            thread=None,
            stop_event=stop,
            pause_event=threading.Event(),
            recovery_required=False,
            allow_promotion=True,
            curriculum_level=0,
            checkpoints=self.cp,
            interrupted=stop.is_set,
            stop=stop.set,
        )
        self.lab = WorldLab(self.learner)
        self.lab.candidate = brain.clone()
        self.lab.candidate.steps = 1
        self.lab.candidate_source = self.lab.source_signature()
        self.lab.configure({"train_worlds": 2, "test_worlds": 2, "max_steps": 8})
        self.old = brain.encode()

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def run_mocked(self, improve):
        def evaluate(model, *args, **kwargs):
            return score(1 if improve and model.steps else 0)

        with (
            patch.object(TextBrain, "evaluate", side_effect=lambda: metric()),
            patch("ugin.transfer.exact_audit", return_value={"accuracy": 0.5}),
            patch("ugin.worldlab.evaluate_worlds", side_effect=evaluate),
            patch("ugin.switchlab.evaluate_policy", side_effect=evaluate),
        ):
            return transfer(self.lab)

    def test_no_gain_keeps_active_model_and_checkpoint(self):
        report = self.run_mocked(False)
        self.assertFalse(report["promoted"])
        self.assertEqual(self.learner.brain.encode(), self.old)
        self.assertEqual(self.cp.load()[0].encode(), self.old)

    def test_success_commits_weights_preserves_corpus_and_previous_checkpoint(self):
        corpus = self.learner.brain.corpus
        report = self.run_mocked(True)
        self.assertTrue(report["promoted"])
        self.assertEqual(self.learner.brain.steps, 1)
        self.assertIs(self.learner.brain.corpus, corpus)
        self.assertEqual(self.cp.load()[0].steps, 1)
        self.assertTrue((self.cp.root / "previous.json").exists())
        self.assertFalse(report["sealed_used"])
        self.assertFalse(report["training_data_imported"])

    def test_switch_regression_blocks_otherwise_improving_maze_weights(self):
        def maze(model,*args,**kwargs): return score(2 if model.steps else 0)
        def switches(model,*args,**kwargs): return score(0 if model.steps else 1)
        with patch.object(TextBrain,'evaluate',side_effect=lambda:metric()), patch('ugin.transfer.exact_audit',return_value={'accuracy':.5}), patch('ugin.worldlab.evaluate_worlds',side_effect=maze), patch('ugin.switchlab.evaluate_policy',side_effect=switches):
            result=transfer(self.lab)
        self.assertFalse(result['promoted'])
        self.assertEqual(self.learner.brain.encode(),self.old)
        self.assertEqual(self.cp.load()[0].encode(),self.old)

    def test_structure_changes_need_existing_usd_path(self):
        self.lab.candidate = self.lab.candidate.grow(layers=1)
        with self.assertRaises(Denied):
            transfer(self.lab)
        self.assertEqual(self.learner.brain.encode(), self.old)

    def test_changed_source_or_revoked_policy_rejects_before_evaluation(self):
        self.learner.allow_promotion = False
        with self.assertRaises(Denied):
            transfer(self.lab)
        self.learner.allow_promotion = True
        self.learner.brain.steps += 1
        with self.assertRaises(Denied):
            transfer(self.lab)

    def test_stop_cannot_commit(self):
        self.learner.stop_event.set()
        with self.assertRaises(Denied):
            self.run_mocked(True)
        self.assertEqual(self.learner.brain.encode(), self.old)

    def test_source_change_during_validation_cannot_commit(self):
        def changing(model, *args, **kwargs):
            self.learner.brain.steps = 3
            return score(1 if model.steps else 0)

        with (
            patch.object(TextBrain, "evaluate", side_effect=lambda: metric()),
            patch("ugin.transfer.exact_audit", return_value={"accuracy": 0.5}),
            patch("ugin.worldlab.evaluate_worlds", side_effect=changing),
            patch("ugin.switchlab.evaluate_policy", return_value=score()),
        ):
            with self.assertRaises(Denied):
                transfer(self.lab)
        self.assertEqual(self.cp.load()[0].encode(), self.old)

    def test_policy_revocation_during_validation_cannot_commit(self):
        def revoking(model, *args, **kwargs):
            self.learner.allow_promotion = False
            return score(1 if model.steps else 0)
        with patch.object(TextBrain, 'evaluate', side_effect=lambda: metric()), patch('ugin.transfer.exact_audit', return_value={'accuracy': .5}), patch('ugin.worldlab.evaluate_worlds', side_effect=revoking), patch('ugin.switchlab.evaluate_policy', return_value=score()):
            with self.assertRaises(Denied):
                transfer(self.lab)
        self.assertEqual(self.cp.load()[0].encode(), self.old)


if __name__ == "__main__":
    unittest.main()

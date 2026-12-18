"""Erfahrungs-/Schema-/Makrotests; kein allgemeiner Intelligenznachweis."""

import copy
import hashlib
import json
import tempfile
import threading
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ugin.common import Denied
from ugin.corpus import builtin_corpus
from ugin.planning import SearchLimits, search
from ugin.release import module_experiment
from ugin.skills import SkillBank
from ugin.store import Store
from ugin.textbrain import Architecture, TextBrain
from ugin.worldlab import Settings, WorldLab, choose_action, evaluate_worlds
from ugin.worldmodel import ObservationModel, constrained_prediction, features
from ugin.worlds import generate, solve, step, suite


class ObservationTests(unittest.TestCase):
    def teach(self, model):
        for world in suite(3, "train", 6, 37):
            for p in range(9):
                for held in (0, 1):
                    for opened in (0, 1):
                        state = (p, held, opened)
                        for action in "NSEWTO":
                            model.learn(
                                world, state, action, step(world, state, action)
                            )

    def test_local_rules_transfer_to_unseen_topologies(self):
        model = ObservationModel()
        self.teach(model)
        used = total = 0
        for world in suite(3, "validation", 6, 64):
            for p in range(9):
                for flags in ((0, 0), (1, 0), (1, 1)):
                    state = (p, *flags)
                    for action in "NSEWTO":
                        expected = step(world, state, action)
                        with patch(
                            "ugin.worldmodel.step",
                            side_effect=AssertionError(
                                "Referenzphysik beim Vorhersagen"
                            ),
                        ):
                            predicted = model.predict(world, state, action)
                        total += 1
                        if predicted is not None:
                            used += 1
                            self.assertEqual(predicted, expected)
        self.assertGreater(used / total, 0.8)

    def test_unknown_or_conflicting_experience_returns_no_prediction(self):
        w = generate(3, 42)
        model = ObservationModel()
        self.assertIsNone(model.predict(w, (0, 0, 0), "N"))
        model.table[features(w, (0, 0, 0), "N")] = Counter(
            {(0, 0, 0, 0): 3, (1, 0, 0, 0): 3}
        )
        self.assertIsNone(model.predict(w, (0, 0, 0), "N"))

    def test_test_worlds_and_false_labels_cannot_be_learned(self):
        model = ObservationModel()
        for split in ("validation", "sealed"):
            w = suite(3, split, 2, 19)[0]
            with self.assertRaises(Denied):
                model.learn(w, (0, 0, 0), "N", step(w, (0, 0, 0), "N"))
        w = suite(3, "train", 2, 19)[0]
        with self.assertRaises(Denied):
            model.learn(w, (0, 0, 0), "N", (99, 0, 0))

    def test_rules_have_roundtrip_and_bounded_schema(self):
        model = ObservationModel()
        self.teach(model)
        self.assertEqual(
            model.serialize(), ObservationModel.load(model.serialize()).serialize()
        )
        for mutation in ("families", "effects", "support", "rows"):
            data = copy.deepcopy(model.serialize())
            if mutation == "families":
                data["families"] = [suite(3, "sealed", 2, 4)[0].family]
            elif mutation == "effects":
                data["rows"][0]["effects"][0] = [999, 0, 0, 0, 1]
            elif mutation == "support":
                data["min_support"] = 1
            else:
                data["rows"] = [None]
            with self.assertRaises(Denied):
                ObservationModel.load(data)

    def test_action_space_cannot_become_host_commands(self):
        w = generate(3, 42)
        for action in ("upload", "NO", "", None):
            with self.assertRaises(Denied):
                features(w, (0, 0, 0), action)


class StructuredDecoderTests(unittest.TestCase):
    def test_real_shared_transformer_emits_valid_structured_state(self):
        brain = TextBrain(Architecture(8, 2, 1, 128))
        w = generate(3, 42)
        result = constrained_prediction(brain, w, (0, 0, 0), "E")
        self.assertIsNotNone(result)
        self.assertTrue(
            0 <= result[0] < 9 and result[1] in (0, 1) and result[2] in (0, 1)
        )

    def test_stop_and_context_limits_are_respected(self):
        brain = TextBrain(Architecture(8, 2, 1, 16))
        w = generate(3, 42)
        with self.assertRaises(Denied):
            constrained_prediction(brain, w, (0, 0, 0), "E")
        brain = TextBrain(Architecture(8, 2, 1, 128))
        with patch.object(brain, "forward", side_effect=AssertionError("nach Stopp")):
            self.assertIsNone(
                constrained_prediction(brain, w, (0, 0, 0), "E", lambda: True)
            )

    def test_adaptive_policy_uses_learned_transitions_without_reference_calls(self):
        brain = TextBrain(Architecture(8, 2, 1, 128))
        model = ObservationModel()
        w = suite(3, "train", 2, 37)[0]
        for action in "NSEWTO":
            for _ in range(2):
                model.learn(w, (0, 0, 0), action, step(w, (0, 0, 0), action))
        with (
            patch("ugin.worldmodel.step", side_effect=AssertionError("Orakel")),
            patch("ugin.worldlab.step", side_effect=AssertionError("Orakel")),
        ):
            action, _ = choose_action(
                brain,
                w,
                (0, 0, 0),
                "adaptive",
                planning=SearchLimits(1, 2, 2),
                dynamics=model,
            )
        self.assertIn(action, "NSEWTO")

    def test_evaluator_forwards_memory_bundle_to_action_selector(self):
        brain = TextBrain(Architecture(8, 2, 1, 128))
        model = ObservationModel()
        skills = SkillBank()
        with patch("ugin.worldlab.choose_action", return_value=("N", None)) as choose:
            evaluate_worlds(
                brain,
                [generate(3, 42, 4)],
                "adaptive",
                1,
                dynamics=model,
                skills=skills,
            )
        self.assertIs(choose.call_args.args[-2], model)
        self.assertIs(choose.call_args.args[-1], skills)


class SkillTests(unittest.TestCase):
    def taught(self):
        bank = SkillBank()
        for w in suite(3, "train", 32, 92):
            bank.observe(w, "".join(solve(w)))
        return bank

    def test_macros_require_successful_training_from_multiple_maps(self):
        bank = self.taught()
        proposals = bank.proposals()
        self.assertTrue(proposals)
        self.assertTrue(all(len(bank.patterns[s]) >= 2 for s in proposals))
        w = suite(3, "validation", 2, 4)[0]
        with self.assertRaises(Denied):
            bank.observe(w, "".join(solve(w)))
        w = suite(3, "train", 2, 4)[0]
        with self.assertRaises(Denied):
            bank.observe(w, "upload")

    def test_skill_bank_roundtrip_and_no_physics_at_retrieval(self):
        bank = self.taught()
        loaded = SkillBank.load(bank.serialize())
        with patch("ugin.skills.step", side_effect=AssertionError("Orakel")):
            self.assertEqual(bank.proposals(), loaded.proposals())
        for value in ("upload", "NN;curl"):
            data = bank.serialize()
            data["patterns"] = {value: [suite(3, "train", 2, 4)[0].family]}
            with self.assertRaises(Denied):
                SkillBank.load(data)

    def test_macro_search_returns_only_first_primitive_and_first_prediction(self):
        edges = {(0, "N"): 1, (1, "E"): 2, (2, "E"): 3}
        result = search(
            0,
            lambda _: ["W", "N"],
            lambda s, a: edges.get((s, a)),
            float,
            SearchLimits(3, 2, 8),
            macros=lambda limit: ["NEE"] if limit >= 3 else [],
        )
        self.assertEqual(result[0], "N")
        self.assertEqual(result[1], 1)
        self.assertEqual(result[2]["path"], "NEE")
        self.assertLessEqual(result[2]["depth"], 3)

    def test_partial_macros_never_count_as_complete_plans(self):
        calls = []

        def predict(s, a):
            calls.append((s, a))
            return s + 1 if a == "N" else None

        result = search(
            0,
            lambda _: ["W"],
            predict,
            float,
            SearchLimits(3, 2, 2),
            macros=lambda _: ["NEE"],
        )
        self.assertTrue(result[2]["fallback"])
        self.assertLessEqual(len(calls), 2)


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.store = Store(root / "state.sqlite")
        brain = TextBrain(Architecture(8, 2, 1, 128))
        brain.corpus = builtin_corpus()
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
            interrupted=stop.is_set,
            stop=stop.set,
            diagnose=Mock(),
        )
        self.lab = WorldLab(self.learner)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def save(self):
        self.lab.candidate_source = self.lab.source_signature()
        for w in suite(3, "train", 4, 92):
            actions = "".join(solve(w))
            self.lab.skills.observe(w, actions)
            for a in "NSEWTO":
                for _ in range(2):
                    self.lab.dynamics.learn(w, (0, 0, 0), a, step(w, (0, 0, 0), a))
        self.lab.save_candidate(self.learner.brain.clone(), "adaptive")

    def test_experience_bundle_survives_restart(self):
        self.save()
        expected = (self.lab.dynamics.serialize(), self.lab.skills.serialize())
        fresh = WorldLab(self.learner)
        fresh.resume()
        self.assertEqual(
            expected, (fresh.dynamics.serialize(), fresh.skills.serialize())
        )

    def test_corrupted_bundle_is_rejected_before_assigning_candidate(self):
        self.save()
        next(self.lab.root.glob("*.experience.json")).write_bytes(b"bad")
        with self.assertRaises(Denied):
            self.lab.resume()
        self.assertIsNone(self.lab.candidate)

    def test_owner_can_disable_and_resize_adaptive_functions(self):
        self.save()
        self.lab.configure(
            {
                "use_memory": False,
                "use_skills": False,
                "skill_capacity": 16,
                "memory_support": 4,
                "skill_families": 3,
            }
        )
        self.assertFalse(self.lab.settings.use_memory)
        self.assertLessEqual(len(self.lab.skills.patterns), 16)
        self.assertEqual(self.lab.dynamics.min_support, 4)
        for bad in (
            {"use_memory": 1},
            {"skill_capacity": 100000},
            {"memory_support": True},
            {"skill_families": 1},
        ):
            with self.assertRaises(Denied):
                self.lab.configure(bad)

    def test_legacy_checkpoint_without_bundle_still_loads(self):
        self.save()
        path = self.lab.root / "candidate.json"
        data = json.loads(path.read_text())
        del data["experience"]
        path.write_text(json.dumps(data))
        self.lab.resume()
        self.assertEqual(self.lab.dynamics.summary()["patterns"], 0)

    def test_old_and_current_bundle_files_are_retained(self):
        self.save()
        old = json.loads((self.lab.root / "candidate.json").read_text())["experience"]
        self.lab.skills = SkillBank(16)
        self.lab.save_candidate(self.learner.brain.clone(), "adaptive")
        self.assertTrue((self.lab.root / (old + ".experience.json")).exists())


class ProtectedBoundaryTests(unittest.TestCase):
    def test_protected_services_cannot_be_source_candidates(self):
        for module in (
            "fileguard",
            "switches",
            "security",
            "defender",
            "common",
            "worlds",
            "structure_policy",
            "training_policy",
            "tools",
        ):
            with self.assertRaises(Denied):
                module_experiment(module, 'print("anything")')

    def test_protected_source_and_core_manifests_remain_unchanged(self):
        project = Path(__file__).resolve().parent.parent
        snapshot = json.loads((project / "tests/protected-v08.json").read_text())
        for name, sha in snapshot.items():
            self.assertEqual(
                hashlib.sha256((project / name).read_bytes()).hexdigest(), sha, name
            )


if __name__ == "__main__":
    unittest.main()

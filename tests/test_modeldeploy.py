"""Positive promotion fixtures use synthetic scores, never claim measured gains."""

import copy
import importlib.util
import json
import shutil
import tempfile
import unittest
import zipfile
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch
    from ugin.app import App
    from ugin.common import Denied
    from ugin.modelbundle import export_bundle, inspect_bundle, load_bundle
    from ugin.modelcore import Model, ModelConfig
    from ugin.modeldata import file_digest, prepare
    from ugin.modeldeploy import Registry, comparison_allowed, subjects_allowed
    from ugin.modelruntime import ModelRuntime
    from ugin.modelsandbox import run_model_job
    from ugin.modeltrain import save_checkpoint

PROJECT = Path(__file__).resolve().parent.parent


def scores(exact, nll):
    domain = {"tokens": 24, "examples": 12, "exact": exact, "nll": nll}
    return domain | {"families": 6, "domains": {"Mathematik": domain.copy()}}


@unittest.skipUnless(TORCH, "Optional training dependency not installed")
class DeploymentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = ModelConfig(
            width=16, layers=1, heads=2, context=96, checkpoint_blocks=False
        )
        torch.manual_seed(81)
        self.model = Model(self.config).eval()
        self.bundle = self.root / "model.npz"
        export_bundle(self.model, self.bundle, "a" * 64)
        self.config_dir = self.root / "config"
        self.config_dir.mkdir()
        for name in ("core.json", "policy.json"):
            shutil.copyfile(PROJECT / "config" / name, self.config_dir / name)
        self.registry = Registry(self.config_dir / "runtime")

    def tearDown(self):
        self.temp.cleanup()

    def fixture_review(
        self, key="1", anchor="b" * 64, baseline_kind="legacy", baseline_sha=None
    ):
        review = key * 32
        folder = self.registry.root / "reviews" / review
        folder.mkdir()
        shutil.copyfile(self.bundle, folder / "model.npz")
        report = {
            "review": review,
            "passed": True,
            "baseline": scores(0, 3),
            "candidate": scores(2, 2),
            "required_domains": ["Mathematik"],
            "audit_families_not_disclosed": True,
            "bundle_sha256": file_digest(self.bundle),
            "candidate_sha256": "a" * 64,
            "legacy_anchor_sha256": anchor,
            "baseline_kind": baseline_kind,
            "baseline_sha256": baseline_sha or anchor,
            "config": asdict(self.config),
            "parameters": self.config.parameters(),
            "steps": 0,
            "resources": {"seconds": 60, "memory_mib": 4096, "max_parameters": 100000},
        }
        (folder / "assessment.json").write_text(json.dumps(report))
        return review, report

    def test_tensor_bundle_roundtrip(self):
        loaded, metadata = load_bundle(self.bundle)
        tokens = torch.tensor([[256, 12, 13]])
        torch.testing.assert_close(self.model(tokens), loaded(tokens), atol=0, rtol=0)
        self.assertEqual(metadata["config"], asdict(self.config))
        with self.assertRaises(ValueError):
            inspect_bundle(self.bundle, max_parameters=1)

    def test_bundle_rejects_extra_and_compressed_entries(self):
        with zipfile.ZipFile(self.bundle, "a") as archive:
            archive.writestr("../unexpected", b"bad")
        with self.assertRaises(ValueError):
            inspect_bundle(self.bundle)
        compressed = self.root / "compressed.npz"
        with zipfile.ZipFile(
            compressed, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            archive.writestr("metadata.json", "{}")
        with self.assertRaises(ValueError):
            inspect_bundle(compressed)

    def test_gate_checks_complete_counts_coverage_gain_and_regression(self):
        _, report = self.fixture_review()
        self.assertTrue(comparison_allowed(report))
        for field, value in [
            ("required_domains", ["Physik"]),
            ("audit_families_not_disclosed", False),
        ]:
            bad = copy.deepcopy(report)
            bad[field] = value
            self.assertFalse(comparison_allowed(bad))
        for field, value in [
            ("nll", float("nan")),
            ("exact", 0),
            ("examples", 13),
            ("families", 1),
            ("exact", True),
        ]:
            bad = copy.deepcopy(report)
            bad["candidate"][field] = value
            self.assertFalse(comparison_allowed(bad))
        bad = copy.deepcopy(report)
        bad["candidate"]["domains"]["Mathematik"]["nll"] = 5
        self.assertFalse(comparison_allowed(bad))

    def test_activation_stale_review_disable_rollback_and_policy(self):
        review, report = self.fixture_review()
        second, _ = self.fixture_review("2")
        first = self.registry.activate(review)
        with self.assertRaises(ValueError):
            self.registry.activate(second)
        self.registry.disable()
        self.assertIsNone(self.registry.active())
        restored = self.registry.rollback()
        self.assertEqual(first, restored)
        # Reviewed files are independent copies, not hardlinks into the active asset.
        (self.registry.root / "reviews" / review / "model.npz").write_bytes(b"changed")
        asset = self.registry.root / "assets" / (report["bundle_sha256"] + ".npz")
        self.assertEqual(file_digest(asset), report["bundle_sha256"])
        (self.config_dir / "policy.json").write_text('{"allow_model_promotion":false}')
        runtime = ModelRuntime(self.registry.root, self.root / "scratch", "b" * 64)
        self.assertFalse(runtime.status()["ready"])
        with self.assertRaises(ValueError):
            self.registry.activate(second)

    def subject_review(self, key, anchor, baseline_kind="legacy", baseline_sha=None):
        """Better in Mathematik and Physik, worse (less sure) in Sprache."""
        review, report = self.fixture_review(key, anchor, baseline_kind, baseline_sha)

        def side(values):
            domains = {name: {"tokens": 24, "examples": 12, "exact": exact, "nll": nll}
                       for name, (exact, nll) in values.items()}
            return {"families": 6, "domains": domains, "tokens": 72, "examples": 36,
                    "exact": sum(d["exact"] for d in domains.values()),
                    "nll": sum(d["nll"] for d in domains.values()) / 3}

        report.update(
            baseline=side({"Mathematik": (0, 3.0), "Physik": (1, 3.0), "Sprache": (0, 3.0)}),
            candidate=side({"Mathematik": (2, 2.0), "Physik": (1, 2.5), "Sprache": (0, 3.5)}),
            required_domains=["Mathematik", "Physik", "Sprache"], passed=False)
        (self.registry.root / "reviews" / review / "assessment.json").write_text(
            json.dumps(report))
        return review, report

    def test_subjects_without_regression_switch_and_the_rest_keep_their_model(self):
        app = App(self.root / "state", config=self.config_dir, use_seed=False)
        try:
            anchor = app.model_runtime.legacy_sha256
            review, report = self.subject_review("3", anchor)
            self.assertFalse(comparison_allowed(report))
            self.assertEqual(subjects_allowed(report), ["Mathematik", "Physik"])
            self.assertEqual(subjects_allowed(report, ["Physik", "Sprache"]), [])  # no gain
            with self.assertRaises(ValueError):  # the whole model did not pass
                self.registry.activate(review)
            self.assertFalse(app.model_runtime.configured)
            granted = self.registry.activate(review, subjects=True)
            self.assertEqual(granted["subjects"], ["Mathematik", "Physik"])
            self.assertIsNone(self.registry.active())
            runtime = app.model_runtime
            self.assertTrue(runtime.configured)
            self.assertEqual([runtime.serves(d) for d in ("Mathematik", "Physik", "Sprache")],
                             [True, True, False])
            status = runtime.status()
            self.assertTrue(status["ready"])
            self.assertEqual(sorted(status["subjects"]), ["Mathematik", "Physik"])
            with self.assertRaises(Denied):
                runtime.descriptor("Sprache")
            with patch.object(runtime, "generate",
                              return_value=("7", granted)) as generate:
                answer = app.chat.neural("Was ist 3+4?", "Mathematik")
            self.assertIn("aktivierten eigenen Modells (Mathematik, beantwortet vom Fach-Experten)",
                          answer)
            self.assertEqual(generate.call_args.kwargs, {"domain": "Mathematik"})
            self.assertIn("[Mathematik] Was ist 3+4?", generate.call_args.args[0])
            with patch.object(runtime, "generate") as generate:
                answer = app.chat.neural("Hallo", "Sprache")
            generate.assert_not_called()
            self.assertIn("noch sehr kleinen Modells", answer)
            # A later candidate is compared with the subject's model, not the old one.
            second, _ = self.subject_review("4", anchor)
            with self.assertRaises(ValueError):
                self.registry.activate(second, subjects=True)
            third, _ = self.subject_review("5", anchor, "bundle", granted["bundle_sha256"])
            self.assertEqual(self.registry.activate(third, subjects=True)["subjects"],
                             ["Mathematik", "Physik"])
            with self.assertRaises(ValueError):
                self.registry.assess(self.bundle, self.bundle, self.bundle, champion="0" * 64)
            (self.registry.root / "subjects.json").write_text("{broken")
            self.assertTrue(runtime.serves("Sprache"))  # never a silent fallback
            self.assertFalse(runtime.status()["ready"])
            self.registry.disable()
            self.assertFalse(runtime.configured)
        finally:
            app.close()

    def test_an_expert_takes_only_the_subjects_it_is_offered_for(self):
        review, _ = self.subject_review("6", "b" * 64)
        with self.assertRaises(ValueError):  # Physik alone shows no gain
            self.registry.activate(review, subjects=["Physik"])
        self.assertEqual(self.registry.subjects(), {})
        granted = self.registry.activate(review, subjects=["Mathematik"])
        self.assertEqual(granted["subjects"], ["Mathematik"])
        self.assertEqual(sorted(self.registry.subjects()), ["Mathematik"])

    def test_the_core_splits_a_calculation_and_hands_each_step_to_mathematik(self):
        app = App(self.root / "state", config=self.config_dir, use_seed=False)
        try:
            runtime = app.model_runtime
            self.assertIn("exakten Rechenwerkzeugs", app.chat.answer("4+3×2"))  # no model yet
            review, _ = self.subject_review("9", runtime.legacy_sha256)
            self.registry.activate(review, subjects=True)  # Mathematik gets its expert
            asked = []

            def expert(prompt, max_new=160, domain=None):
                asked.append((prompt.rsplit("Was ist ", 1)[1].split("?")[0], domain))
                return {"3*2": "6", "4+6": "11", "5/2": "5/2", "10/(5/2)": "4"}[asked[-1][0]], None

            with patch.object(runtime, "generate", side_effect=expert):
                answer = app.chat.answer("4+3×2")
            self.assertEqual(asked, [("3*2", "Mathematik"), ("4+6", "Mathematik")])
            self.assertIn("1. 3*2 → Mathematik-Experte: 6 ✓", answer)
            self.assertIn("2. 4+6 → Mathematik-Experte: 11 ✗, richtig ist 10", answer)
            self.assertIn("Ergebnis: 4+3×2 = 10", answer)  # the checked value counts
            asked.clear()
            with patch.object(runtime, "generate", side_effect=expert):
                answer = app.chat.answer("(4+6)/(5/2)")
            self.assertIn("Ergebnis: (4+6)/(5/2) = 4", answer)
            self.assertEqual(asked[-1][0], "10/(5/2)")  # a result keeps its grouping
            with patch.object(runtime, "generate") as never:
                self.assertIn("x = 4", app.chat.answer("x+5=9"))  # equations: calculator
            never.assert_not_called()
        finally:
            app.close()

    def test_the_chat_asks_the_core_for_the_subject_once_it_has_shown_it_can(self):
        def side(routing_exact):
            domains = {"Mathematik": {"tokens": 24, "examples": 12, "exact": 2, "nll": 2.0},
                       "Fachwahl": {"tokens": 24, "examples": 12, "exact": routing_exact, "nll": 2.0}}
            return {"families": 6, "domains": domains, "tokens": 48, "examples": 24,
                    "exact": 2 + routing_exact, "nll": 2.0}

        app = App(self.root / "state", config=self.config_dir, use_seed=False)
        try:
            runtime = app.model_runtime
            for key, routing_exact, routes in (("7", 11, False), ("8", 12, True)):
                review, report = self.fixture_review(key, app.model_runtime.legacy_sha256)
                report.update(baseline=side(0) | {"exact": 0, "nll": 3.0},
                              candidate=side(routing_exact))
                report["baseline"]["domains"] = {
                    name: value | {"exact": 0, "nll": 3.0}
                    for name, value in report["baseline"]["domains"].items()}
                report["required_domains"] = ["Mathematik"]
                self.assertTrue(comparison_allowed(report))
                (self.registry.root / "reviews" / review / "assessment.json").write_text(
                    json.dumps(report))
                if key == "8":
                    self.registry.disable()
                self.registry.activate(review)
                self.assertEqual(runtime.routes(), routes)  # all 12, as good as the router
            with patch.object(runtime, "generate", return_value=("Mathematik", None)) as ask:
                self.assertEqual(app.chat.core_subject("Was ist 3+4?"), "Mathematik")
            self.assertIn("[Fachwahl] Zu welchem Fach gehört: Was ist 3+4?", ask.call_args.args[0])
            with patch.object(runtime, "generate", return_value=("Kochen", None)):
                self.assertIsNone(app.chat.core_subject("Was ist 3+4?"))  # unknown: router
            with patch.object(runtime, "descriptor", side_effect=OSError("active.json weg")):
                self.assertIsNone(app.chat.core_subject("Was ist 3+4?"))  # fails soft
            self.assertEqual(ask.call_args.kwargs["domain"], "Fachwahl")
            # A model taken over only for subject recognition is the one asked.
            whole = self.registry.active()
            self.registry.disable()
            self.registry.activate(review, subjects=True)  # the last fixture: all 12 right
            self.assertIsNone(self.registry.active())
            self.assertIn("Fachwahl", self.registry.subjects())
            self.assertTrue(runtime.routes())
            (self.registry.root / "reviews" / whole["review"] / "assessment.json").write_text("{}")
            self.assertFalse(runtime.routes())  # a changed assessment counts for nothing
        finally:
            app.close()

    def test_a_broken_subject_entry_never_falls_back_to_the_whole_model(self):
        review, _ = self.fixture_review()
        self.registry.activate(review)
        runtime = ModelRuntime(self.registry.root, self.root / "scratch", "b" * 64)
        self.assertEqual(runtime.descriptor("Sprache")[0]["review"], review)
        (self.registry.root / "subjects.json").write_text(
            json.dumps({"schema": 1, "subjects": {"Sprache": None}}))
        with self.assertRaises(Denied):
            runtime.descriptor("Sprache")
        self.assertEqual(runtime.descriptor("Physik")[0]["review"], review)

    def test_tampered_or_failed_candidate_never_activates(self):
        review, report = self.fixture_review()
        report["passed"] = False
        (self.registry.root / "reviews" / review / "assessment.json").write_text(
            json.dumps(report)
        )
        with self.assertRaises(ValueError):
            self.registry.activate(review)
        self.assertIsNone(self.registry.active())
        report["passed"] = True
        (self.registry.root / "reviews" / review / "assessment.json").write_text(
            json.dumps(report)
        )
        (self.registry.root / "reviews" / review / "model.npz").write_bytes(b"broken")
        with self.assertRaises(ValueError):
            self.registry.activate(review)

    def test_runtime_real_sandbox_chat_and_legacy_training_guard(self):
        app = App(self.root / "state", config=self.config_dir, use_seed=False)
        try:
            review, _ = self.fixture_review(anchor=app.model_runtime.legacy_sha256)
            self.registry.activate(review)
            self.assertTrue(app.model_runtime.status()["ready"])
            answer = app.chat.answer("Modell: Hallo")
            self.assertIn("Ausgabe des aktivierten eigenen Modells", answer)
            self.assertEqual(app.status()["chat_model"]["backend"], "scalable")
            app.store.message("user", "Merke 7")
            app.store.message("assistant", "OK")
            with patch.object(
                app.model_runtime,
                "generate",
                return_value=("7", self.registry.active()),
            ) as generate:
                app.chat.answer("Modell: Zahl?")
            contextual = generate.call_args.args[0]
            self.assertIn("Merke 7", contextual)
            self.assertEqual(contextual.count("Zahl?"), 1)
            with self.assertRaises(Denied):
                app.handle(app.owner_uid, {"op": "learning.start", "params": {}})
            self.assertIn("große Chatmodell", app.chat.answer("Kontext: 256"))
            descriptor = self.registry.active()
            asset = (
                self.registry.root / "assets" / (descriptor["bundle_sha256"] + ".npz")
            )
            asset.write_bytes(b"corrupted")
            self.assertFalse(app.model_runtime.status()["ready"])
            self.assertIn("verändert", app.chat.answer("Modell: Hallo"))
        finally:
            app.close()

    def test_missing_sandbox_and_cancellation_have_no_fallback(self):
        with patch("ugin.modelsandbox.shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                run_model_job({"operation": "infer"}, {}, self.root / "no-sandbox")
        with self.assertRaises(RuntimeError):
            run_model_job(
                {
                    "operation": "infer",
                    "prompt": "test",
                    "max_new": 10,
                    "max_parameters": 100000,
                },
                {"candidate": self.bundle},
                self.root / "cancelled",
                seconds=60,
                cancelled=lambda: True,
            )
        self.assertFalse((self.root / "cancelled/report.json").exists())

    def test_production_registry_requires_separate_root_owner(self):
        review, _ = self.fixture_review()
        self.registry.activate(review)
        runtime = ModelRuntime(
            self.registry.root, self.root / "scratch", "b" * 64, production=True
        )
        self.assertFalse(runtime.status()["ready"])

    def test_real_independent_assessment_rejects_untrained_candidate(self):
        def dataset(name):
            source, target = (
                self.root / (name + ".jsonl"),
                self.root / (name + ".sqlite"),
            )
            rows = [
                dict(
                    domain=domain,
                    question=f"{name} {domain} Aufgabe {n}?",
                    answer=str(n),
                    family=f"{name}-{domain}-{n}",
                    provenance="synthetic test",
                    license="local",
                )
                for domain in (
                    "Sprache",
                    "Mathematik",
                    "Physik",
                    "Logik",
                    "Forschung",
                    "Programmierung",
                )
                for n in range(16)
            ]
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            prepare(source, target, 96)
            return target

        training, audit = dataset("training"), dataset("audit")
        checkpoint = self.root / "candidate.pt"
        self.model.training_history = [file_digest(training)]
        self.model.history_complete = True
        save_checkpoint(
            checkpoint,
            self.model,
            None,
            0,
            file_digest(training),
            {},
            torch.Generator(),
        )
        result = self.registry.assess(
            checkpoint,
            training,
            audit,
            PROJECT / "ugin/textseed/model.npz",
            seconds=120,
        )
        self.assertTrue(result["audit_families_not_disclosed"])
        self.assertFalse(result["passed"])
        with self.assertRaises(ValueError):
            self.registry.activate(result["review"])
        self.assertIsNone(self.registry.active())
        # An ancestor containing audit families must be accounted for and rejected.
        self.model.training_history.append(file_digest(audit))
        historical = self.root / "historical.pt"
        save_checkpoint(
            historical,
            self.model,
            None,
            0,
            file_digest(training),
            {},
            torch.Generator(),
        )
        with self.assertRaises(RuntimeError):
            self.registry.assess(
                historical,
                training,
                audit,
                PROJECT / "ugin/textseed/model.npz",
                seconds=60,
            )
        with self.assertRaises(RuntimeError):
            self.registry.assess(
                historical,
                training,
                audit,
                PROJECT / "ugin/textseed/model.npz",
                seconds=60,
                prior_training_data=[audit],
            )
        with self.assertRaises(RuntimeError):
            self.registry.assess(
                checkpoint,
                training,
                training,
                PROJECT / "ugin/textseed/model.npz",
                seconds=60,
            )


if __name__ == "__main__":
    unittest.main()

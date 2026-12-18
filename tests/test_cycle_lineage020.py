"""Coordinator binding checks; synthetic runner output is not model evidence."""

import json
import unittest
from pathlib import Path

import test_modelcycle as fixtures

from ugin.modelcycle import run


class CycleLineageBindingTests(unittest.TestCase):
    setUp = fixtures.CycleTests.setUp
    tearDown = fixtures.CycleTests.tearDown
    setup_lab = fixtures.CycleTests.setup_lab
    fake = fixtures.CycleTests.fake

    def test_changed_parent_bundle_stops_before_second_training(self):
        self.setup_lab(rounds=2)

        def changed(args, log, stop, seconds):
            self.fake(args, log, stop, seconds)
            if args[0] == "ugin.modeldeploy":
                report = json.loads(Path(log).read_text())
                (
                    self.registry / "reviews" / report["review"] / "model.npz"
                ).write_bytes(b"replaced after assessment")

        with self.assertRaisesRegex(ValueError, "initializer bundle changed"):
            run(self.lab, self.registry, changed)
        self.assertEqual(sum(a[0] == "ugin.modeltrain" for a in self.calls), 1)

    def test_wrong_reviewed_settings_do_not_commit_round(self):
        self.setup_lab(rounds=1)

        def wrong_settings(args, log, stop, seconds):
            self.fake(args, log, stop, seconds)
            if args[0] == "ugin.modeldeploy":
                report = json.loads(Path(log).read_text())
                report["settings"]["seed"] += 1
                Path(log).write_text(json.dumps(report))

        with self.assertRaisesRegex(ValueError, "cycle training inputs"):
            run(self.lab, self.registry, wrong_settings)
        self.assertEqual(
            json.loads((self.lab / "state.json").read_text())["rounds"], []
        )

    def test_legacy_review_requires_actual_prior_data_for_bootstrap(self):
        self.setup_lab(rounds=2)

        def legacy(args, log, stop, seconds):
            self.fake(args, log, stop, seconds)
            if args[0] == "ugin.modeldeploy":
                report = json.loads(Path(log).read_text())
                report.pop("lineage")
                Path(log).write_text(json.dumps(report))

        run(self.lab, self.registry, legacy)
        audits = [a for a in self.calls if a[0] == "ugin.modeldeploy"]
        self.assertIn("--initializer-bundle", audits[1])
        self.assertIn("--prior-training-data", audits[1])


if __name__ == "__main__":
    unittest.main()

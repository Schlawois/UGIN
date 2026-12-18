"""Independent recovery and controlled-comparison checks for strategy pilots."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from ugin.trainservice import digest, initialize_directory, latest

PROJECT = Path(__file__).resolve().parent.parent


class InitializationCommitTests(unittest.TestCase):
    def test_failure_before_commit_preserves_diagnostics_and_allows_fresh_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "trial"

            def fail(target):
                target.mkdir()
                (target / "partial.json").write_text("unfinished")
                raise OSError("simulated interrupted initialization")

            with self.assertRaisesRegex(OSError, "interrupted initialization"):
                initialize_directory(fail, home)
            self.assertFalse(home.exists())
            attempts = list(home.parent.glob("trial.creating-*"))
            self.assertEqual(len(attempts), 1)
            self.assertEqual((attempts[0] / "partial.json").read_text(), "unfinished")

            def complete(target):
                target.mkdir()
                (target / "plan.sha256").write_text("committed")
                (target / "state.json").write_text('{"state":"ready"}')
                return {"initialized": True}

            self.assertEqual(
                initialize_directory(complete, home), {"initialized": True}
            )
            self.assertTrue((home / "state.json").is_file())
            self.assertFalse((home / "partial.json").exists())
            with self.assertRaises(FileExistsError):
                initialize_directory(complete, home)
            self.assertEqual((home / "plan.sha256").read_text(), "committed")

    def test_historical_incomplete_target_is_retained_and_replaced_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "trial"
            home.mkdir()
            (home / "partial.json").write_text("historical interrupted copy")

            def complete(target):
                target.mkdir()
                (target / "plan.sha256").write_text("committed")

            initialize_directory(complete, home)
            old = list(home.parent.glob("trial.incomplete-*"))
            self.assertEqual(len(old), 1)
            self.assertEqual(
                (old[0] / "partial.json").read_text(), "historical interrupted copy"
            )
            self.assertTrue((home / "plan.sha256").is_file())


@unittest.skipUnless(
    sys.platform == "linux" and importlib.util.find_spec("torch") is not None,
    "Linux controlled pilot runtime with optional Torch",
)
class ControlledStrategyComparisonTests(unittest.TestCase):
    def test_two_real_pilots_share_inputs_recover_partial_init_and_resume_idempotently(
        self,
    ):
        import torch

        from ugin import metastudy
        from ugin.modeldata import prepare
        from ugin.modeltrain import load_checkpoint

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data.sqlite"
            prepare(PROJECT / "config/model/demo.jsonl", data, 128)
            home = root / "comparison"
            metastudy.initialize(
                home,
                PROJECT / "config/model/smoke.json",
                data,
                steps=1,
                rates=(0.0001, 0.001),
            )
            partial = home / "trial-0"
            partial.mkdir()
            (partial / "partial.json").write_text("interrupted")
            metastudy.command(home, "run")
            state = metastudy.run(home, max_seconds=120)
            self.assertEqual(state["phase"], "completed")
            self.assertEqual(len(state["trials"]), 2)
            self.assertEqual(len(list(home.glob("trial-0.incomplete-*"))), 1)
            plans = [
                json.loads((home / f"trial-{i}" / "plan.json").read_text())
                for i in (0, 1)
            ]
            for key in (
                "config_sha256",
                "data_sha256",
                "initialize_sha256",
                "steps",
                "batch",
                "focus_domain",
            ):
                self.assertEqual(plans[0][key], plans[1][key], key)
            self.assertNotEqual(plans[0]["lr"], plans[1]["lr"])
            initial_sha = digest(home / "initial.npz")
            for i, row in enumerate(state["trials"]):
                self.assertEqual(row["initial_sha256"], initial_sha)
                self.assertEqual(
                    digest(home / f"trial-{i}" / "initialize.npz"), initial_sha
                )
                report = json.loads((home / row["report"]).read_text())
                self.assertEqual(report["candidate"]["split"], "validation")
                self.assertFalse(report["main_model_activated"])
                self.assertEqual(
                    report["baseline"],
                    json.loads((home / state["trials"][0]["report"]).read_text())[
                        "baseline"
                    ],
                )
            first, first_state = load_checkpoint(latest(home / "trial-0")[1], "cpu")
            second, second_state = load_checkpoint(latest(home / "trial-1")[1], "cpu")
            self.assertEqual(first_state["step"], 1)
            self.assertEqual(second_state["step"], 1)
            self.assertTrue(
                torch.equal(first_state["sampler_rng"], second_state["sampler_rng"])
            )
            self.assertTrue(
                any(
                    not torch.equal(a, b)
                    for a, b in zip(first.parameters(), second.parameters())
                )
            )
            attempts_before = sorted(str(p) for p in home.glob("trial-*/attempts/*"))
            self.assertEqual(metastudy.run(home, max_seconds=10), state)
            self.assertEqual(
                sorted(str(p) for p in home.glob("trial-*/attempts/*")), attempts_before
            )
            report_path = home / state["trials"][0]["report"]
            report_path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "review changed"):
                metastudy.run(home, max_seconds=10)


if __name__ == "__main__":
    unittest.main()

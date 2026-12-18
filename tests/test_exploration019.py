import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import roundmemo


@unittest.skipUnless(
    sys.platform == "linux"
    and importlib.util.find_spec("torch")
    and shutil.which("bwrap"),
    "Optional Linux training sandbox",
)
class IntegratedExplorationTests(unittest.TestCase):
    def setUp(self):
        roundmemo.enable(self)

    def test_learning_round_connects_research_graphs_and_memory_without_promotion(self):
        from ugin.learningplan import command, initialize, run
        from ugin.modelbundle import inspect_bundle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "width": 16,
                        "layers": 1,
                        "heads": 2,
                        "context": 192,
                        "expansion": 3,
                        "checkpoint_blocks": False,
                    }
                )
            )
            home = root / "learning"
            initialize(
                home,
                rounds=1,
                steps=1,
                config=config,
                strategy_mode="adaptive",
                meta_steps=1,
                explore=True,
            )
            command(home, "run")
            result = run(home, max_seconds=180)
            self.assertEqual(result["phase"], "budget_complete")
            self.assertEqual(len(result["rounds"]), 1)
            report_path = home / result["rounds"][0]["exploration_report"]
            report = json.loads(report_path.read_text())
            self.assertIn(
                report["research_generation"]["status"],
                ("invalid_generation", "proposed_unverified"),
            )
            self.assertEqual(report["research_reviews"], [])
            self.assertEqual(len(report["architecture_search"]["trials"]), 2)
            self.assertTrue(
                all(
                    row["status"] == "completed"
                    for row in report["architecture_search"]["trials"]
                )
            )
            self.assertEqual(
                report["architecture_search"]["selection_split"], "validation"
            )
            self.assertFalse(report["main_model_activated"])
            metadata, _ = inspect_bundle(
                report_path.parent / "architecture-candidate.npz"
            )
            self.assertEqual(metadata["config"]["kind"], "graph")
            self.assertTrue((home / "research").is_dir())
            self.assertTrue((home / "memory.sqlite").is_file())
            self.assertFalse((home / "active.json").exists())
            # Completed hooks must not be repeated by another invocation.
            self.assertEqual(run(home, max_seconds=5), result)


if __name__ == "__main__":
    unittest.main()

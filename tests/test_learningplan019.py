import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import roundmemo

from ugin.learningplan import command, extend, initialize, run
from ugin.modeldata import Dataset
from ugin.store import Store


@unittest.skipUnless(
    sys.platform == "linux" and importlib.util.find_spec("torch"),
    "Integrated Linux supervisor with optional Torch",
)
class LearningPlanTests(unittest.TestCase):
    def setUp(self):
        roundmemo.enable(self)

    def test_two_real_curriculum_rounds_transfer_strategy_memory_and_resume(self):
        from ugin.modelbundle import load_bundle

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
            initialize(home, rounds=2, steps=2, max_level=1, config=config)
            command(home, "run")
            result = run(home, max_seconds=900)  # 50-step pilots, exact checkpoints
            self.assertEqual(result["phase"], "budget_complete")
            self.assertEqual(len(result["rounds"]), 2)
            self.assertEqual(
                result["level"], 0
            )  # Random tiny models cannot claim mastery.
            seeds = set()
            for row in result["rounds"]:
                comparison = json.loads(
                    (home / row["bundle"])
                    .parent.parent.joinpath("strategies/state.json")
                    .read_text()
                )
                self.assertEqual(comparison["phase"], "completed")
                self.assertEqual(len(comparison["trials"]), 2)
                self.assertEqual(
                    len({trial["initial_sha256"] for trial in comparison["trials"]}), 1
                )
                self.assertEqual(
                    len({trial["data_sha256"] for trial in comparison["trials"]}), 1
                )
                self.assertEqual(
                    len({trial["lr"] for trial in comparison["trials"]}), 2
                )
                # One seed for both pilots of a round, a new one every round.
                self.assertEqual(len({trial["seed"] for trial in comparison["trials"]}), 1)
                seeds.add(comparison["trials"][0]["seed"])
                self.assertEqual(row["strategy_selection"], "controlled_validation")
                self.assertTrue(math.isfinite(row["relative_nll_gain"]))
                review = json.loads((home / row["report"]).read_text())
                self.assertFalse(review["main_model_activated"])
                self.assertEqual(review["candidate"]["split"], "validation")
                self.assertEqual(
                    review["few_shot_experiment"]["demonstrations_from"], "train"
                )
                self.assertFalse(review["few_shot_experiment"]["weights_updated"])
            self.assertEqual(len(seeds), 2)
            model, _ = load_bundle(home / result["rounds"][-1]["bundle"])
            self.assertTrue(model.history_complete)
            store = Store(home / "memory.sqlite")
            try:
                self.assertEqual(
                    store.execute("SELECT count(*) FROM knowledge_claims").fetchone()[
                        0
                    ],
                    2,
                )
            finally:
                store.db.close()
            current = home / result["rounds"][0]["bundle"]
            dataset = Dataset(current.parent.parent / "data.sqlite", "validation", 192)
            try:
                domains = {dataset[i][2]["domain"] for i in range(len(dataset))}
                self.assertTrue(
                    {
                        "Mathematik",
                        "Logik",
                        "Sprache",
                        "Programmierung",
                        "Physik",
                        "Forschung",
                    }.issubset(domains)
                )
            finally:
                dataset.close()
            previous = json.loads((home / "state.json").read_text())
            previous["error"] = (
                "A historical failure must not survive a successful recovery"
            )
            (home / "state.json").write_text(json.dumps(previous))
            self.assertEqual(run(home, max_seconds=10), result)
            self.assertEqual(len(list((home / "rounds").iterdir())), 2)
            self.assertFalse((home / "active.json").exists())
            extension = extend(home, 1)
            self.assertEqual(extension["authorized_rounds"], 3)
            self.assertFalse(extension["training_started"])
            self.assertEqual(len(list((home / "rounds").iterdir())), 2)
            self.assertEqual(
                json.loads((home / "state.json").read_text())["rounds"],
                result["rounds"],
            )


if __name__ == "__main__":
    unittest.main()

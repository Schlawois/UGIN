"""Independent control-boundary regression checks, without heavy training."""

import importlib.util
import json
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ugin import learningplan


@unittest.skipUnless(
    sys.platform == "linux" and importlib.util.find_spec("torch") is not None,
    "Integrated Linux training supervisor with optional Torch",
)
class LearningDeadlineReviewTests(unittest.TestCase):
    def test_new_descendant_is_paused_resumed_and_killed_despite_group_exit_race(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            child = mock.Mock(pid=1001)
            child.poll.return_value = None
            samples = [
                {"cpu_seconds": 0, "rss_bytes": 0, "pids": pids}
                for pids in ([1001], [1001, 1002], [1001, 1002], [1001, 1002])
            ]
            with (
                mock.patch.object(learningplan.subprocess, "Popen", return_value=child),
                mock.patch.object(
                    learningplan,
                    "hardware",
                    return_value={"ram_bytes": 1024**3, "cpu_capacity": 2},
                ),
                mock.patch.object(
                    learningplan, "process_usage", return_value={"rss_bytes": 0}
                ),
                mock.patch.object(
                    learningplan, "process_tree_usage", side_effect=samples
                ),
                mock.patch.object(
                    learningplan,
                    "read",
                    side_effect=[
                        {"desired": value}
                        for value in ("pause", "pause", "run", "stop")
                    ],
                ),
                mock.patch.object(learningplan.time, "monotonic", return_value=0),
                mock.patch.object(learningplan.time, "sleep"),
                # bounded_task reads the thermal sensor since 0.21; keep this
                # mocked control-flow test independent of the host temperature.
                mock.patch("ugin.trainservice.cpu_temperature", return_value=None),
                mock.patch.object(learningplan.os, "kill") as kill,
                mock.patch.object(
                    learningplan.os, "killpg", side_effect=ProcessLookupError
                ),
                self.assertRaisesRegex(InterruptedError, "Owner stopped"),
            ):
                learningplan.bounded_task(
                    "lesson-review",
                    [],
                    root / "review.log",
                    seconds=10,
                    control_home=root,
                )
            kill.assert_any_call(1002, signal.SIGSTOP)
            kill.assert_any_call(1002, signal.SIGCONT)
            kill.assert_any_call(1001, signal.SIGKILL)
            kill.assert_any_call(1002, signal.SIGKILL)
            child.wait.assert_called_once()

    def test_postprocessing_does_not_start_after_total_budget_is_spent(self):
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
            learningplan.initialize(
                home, rounds=1, steps=1, config=config, strategy_mode="adaptive"
            )
            learningplan.command(home, "run")
            folder = home / "rounds" / "test"
            folder.mkdir()
            (folder / "data.sqlite").write_bytes(b"placeholder")
            (folder / "round.json").write_text(
                json.dumps(
                    {
                        "level": 0,
                        "lr": 0.001,
                        "data_sha256": learningplan.digest(folder / "data.sqlite"),
                    }
                )
            )
            clock = [0.0]

            def training(*args, **kwargs):
                clock[0] = 10.0
                return {"state": "completed"}

            with (
                mock.patch.object(learningplan, "prepare_round", return_value=folder),
                mock.patch.object(learningplan, "train_command"),
                mock.patch.object(learningplan, "run_training", side_effect=training),
                mock.patch.object(
                    learningplan, "latest", return_value=(1, root / "checkpoint.pt")
                ),
                mock.patch.object(
                    learningplan.time, "monotonic", side_effect=lambda: clock[0]
                ),
                mock.patch.object(learningplan, "bounded_task") as postprocess,
            ):
                result = learningplan.run(home, max_seconds=10)
            self.assertEqual(result["phase"], "stopped")
            self.assertEqual(result["current"], "rounds/test")
            self.assertEqual(result["rounds"], [])
            postprocess.assert_not_called()


if __name__ == "__main__":
    unittest.main()

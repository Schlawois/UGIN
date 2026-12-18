"""Decision 17: a bigger model that starts with the same answers, the owner's
grow command of the learning plan, and the pruning of recorded rounds."""

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import roundmemo

from ugin import continuous, learningplan
from ugin.common import canonical

TINY = {"width": 16, "layers": 1, "heads": 2, "context": 192, "expansion": 3,
        "checkpoint_blocks": False}
TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH, "Torch model")
class WidenTests(unittest.TestCase):
    def setUp(self):
        import torch

        from ugin.modelcore import Model, ModelConfig

        torch.manual_seed(5)
        self.torch = torch
        self.model = Model(ModelConfig(**TINY | {"context": 64})).eval()
        with torch.no_grad():  # as after training: no weight at its initial value
            for value in self.model.parameters():
                value.add_(torch.randn_like(value) * 0.3)
        self.tokens = torch.randint(0, 256, (3, 40))

    def test_wider_and_deeper_model_gives_the_same_logits(self):
        big = self.model.widened(48).grown(2)
        self.assertEqual((big.config.width, big.config.heads, big.config.layers), (48, 6, 3))
        with self.torch.no_grad():
            difference = (self.model(self.tokens) - big(self.tokens)).abs().max()
        self.assertLess(float(difference), 1e-4)
        prompt = self.tokens[0, :10].tolist()
        self.assertEqual(self.model.generate(prompt, 12), big.generate(prompt, 12))

    def test_new_units_learn(self):
        from ugin.modeltrain import loss_sum

        big = self.model.widened(32).grown(1).train()
        optimizer = self.torch.optim.AdamW(big.parameters(), lr=0.003)
        labels = self.tokens.roll(-1, 1)
        losses = []
        for _ in range(30):
            value, count = loss_sum(big, self.tokens, labels)
            (value / count).backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append((value / count).item())
        self.assertLess(losses[-1], losses[0] * 0.8)
        self.assertGreater(big.embedding.weight[:, 16:].abs().max().item(), 0)
        self.assertGreater(big.blocks[1].down.weight.abs().max().item(), 0)

    def test_width_only_grows_in_whole_heads(self):
        for width in (8, 20, 16.0):
            with self.assertRaises(ValueError):
                self.model.widened(width)


@unittest.skipUnless(TORCH, "Torch model")
class CalibrationTests(unittest.TestCase):
    def test_temperature_keeps_answers_and_lowers_validation_loss(self):
        import contextlib
        import io

        import torch

        from ugin import lessonworker
        from ugin.modeldata import Dataset, balanced_indices, prepare
        from ugin.modeltrain import evaluate, load_checkpoint, train

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, config = root / "data.sqlite", root / "config.json"
            prepare(Path(__file__).resolve().parents[1] / "config/model/demo.jsonl", data, 128)
            config.write_text(json.dumps(TINY | {"context": 128}))
            args = SimpleNamespace(
                data=str(data), config=str(config), output=str(root / "run"), device="cpu",
                precision="float32", steps=30, batch=4, accumulate=1, lr=0.01, warmup=1,
                seed=5, eval_every=30, eval_limit=6, control_dir=None, focus_domain=None,
                microbatch=None, checkpoint_seconds=0, resume=None, initialize=None,
                initialize_bundle=None)
            with contextlib.redirect_stdout(io.StringIO()):
                train(args)
            source = root / "run/step-000000030.pt"
            result = lessonworker.calibrate(source, data, root / "calibrated.pt")
            self.assertIn(result["temperature"], lessonworker.TEMPERATURES)
            before, state = load_checkpoint(source, "cpu")
            after, calibrated = load_checkpoint(root / "calibrated.pt", "cpu")
            self.assertEqual((calibrated["step"], calibrated["data_sha256"], calibrated["settings"]),
                             (state["step"], state["data_sha256"], state["settings"]))
            self.assertEqual(calibrated["training_lineage"], state["training_lineage"])
            self.assertTrue(torch.allclose(after.norm.weight * result["temperature"],
                                           before.norm.weight, atol=1e-6))
            dataset = Dataset(data, "validation", 128)
            try:
                rows = balanced_indices(dataset, 384)
                old = evaluate(before, dataset, len(rows), exact=True, indices=rows)
                new = evaluate(after, dataset, len(rows), exact=True, indices=rows)
            finally:
                dataset.close()
            self.assertLessEqual(new["nll"], old["nll"] + 1e-9)
            self.assertEqual([f["generated"] for f in new["failures"]],
                             [f["generated"] for f in old["failures"]])
            with self.assertRaises(FileExistsError):  # checkpoints are never overwritten
                lessonworker.calibrate(source, data, root / "calibrated.pt")


class PruneTests(unittest.TestCase):
    def test_checkpoints_and_start_copies_go_but_nothing_behind_a_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            keep = [root / "round/review/model.npz", root / "round/training/metrics.jsonl",
                    root / "outside/step-000000001.pt"]
            gone = [root / "round/training/attempts/a/step-000000100.pt",
                    root / "round/training/initialize.npz", root / "round/strategies/initial.npz"]
            for path in keep + gone:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
            (root / "round/link").symlink_to(root / "outside")
            learningplan.prune(root / "round", keep=gone[0])  # the accepted candidate
            self.assertTrue(all(path.exists() for path in [*keep, gone[0]]))
            self.assertFalse(any(path.exists() for path in gone[1:]))
            learningplan.prune(root / "round")
            self.assertFalse(gone[0].exists())


class StatusTests(unittest.TestCase):
    def test_short_status_names_the_model_size(self):
        text = continuous.summary({"effective": "stopped", "desired": "stop",
                                   "learning": {"model": {"layers": 8, "width": 384}}})
        self.assertIn("Modell: 8 Schichten · Breite 384", text.splitlines())


@unittest.skipUnless(sys.platform == "linux", "Linux learning supervisor")
class SupervisorGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        (root / "config.json").write_text(json.dumps(TINY))
        self.home = root / "learning"
        learningplan.initialize(self.home, rounds=2, steps=1, config=root / "config.json",
                                strategy_mode="adaptive")

    def tearDown(self):
        self.temp.cleanup()

    def test_only_the_live_bundle_is_checked_on_every_run(self):
        state = learningplan.read(self.home / "state.json")
        for name in ("old.npz", "live.npz"):
            (self.home / name).write_bytes(name.encode())
            state["rounds"].append({"bundle": name, "accepted": True,
                                    "bundle_sha256": learningplan.digest(self.home / name)})
        learningplan.write(self.home / "state.json", state)
        (self.home / "old.npz").write_bytes(b"superseded, never read again")
        self.assertEqual(learningplan.run(self.home, max_seconds=5)["phase"], "budget_complete")
        (self.home / "live.npz").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            learningplan.run(self.home, max_seconds=5)

    def test_only_the_newest_rounds_and_the_models_in_use_keep_their_model(self):
        plan = learningplan.plan_at(self.home)
        state = learningplan.read(self.home / "state.json")

        def record(accepted):
            path = self.home / f"m{len(state['rounds'])}.npz"
            path.write_bytes(b"model")
            state["rounds"].append({"bundle": path.name, "accepted": accepted})
            learningplan.thin(self.home, state, plan)
            return path

        models = [record(index < 2) for index in range(learningplan.KEEP_MODELS + 2)]
        # Round 1 is live (the newest accepted one), round 0 is what it started from.
        self.assertTrue(all(path.exists() for path in models))
        models.append(record(False))  # now round 2 leaves the newest rounds
        self.assertEqual([path.name for path in models if not path.exists()], ["m2.npz"])
        # A new live model started from round 1: round 0 is no longer needed.
        models.append(record(True))
        self.assertEqual([path.name for path in models if not path.exists()],
                         ["m0.npz", "m2.npz", "m3.npz"])
        old = dict(plan, schema=1)  # an old plan's upgrade still chooses among all models
        state["rounds"].append({"bundle": "kept.npz", "accepted": False})
        learningplan.thin(self.home, state, old)
        self.assertTrue(models[4].exists())

    def test_no_round_starts_without_room_for_its_checkpoints(self):
        learningplan.command(self.home, "run")
        with (
            mock.patch.object(learningplan.shutil, "disk_usage",
                              return_value=SimpleNamespace(free=2 * 1024**3)),
            self.assertRaises(RuntimeError),
        ):
            learningplan.run(self.home, max_seconds=5)
        self.assertEqual(learningplan.read(self.home / "state.json")["phase"], "error")


@unittest.skipUnless(sys.platform == "linux" and TORCH, "Integrated Linux supervisor")
class GrowTests(unittest.TestCase):
    def setUp(self):
        roundmemo.enable(self)

    def test_grow_keeps_answers_and_history_and_rounds_continue(self):
        import torch

        from ugin.modelbundle import bundle_lineage, load_bundle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(TINY))
            home = root / "learning"
            # 20 steps: the round is surely better than random weights (accepted).
            learningplan.initialize(home, rounds=1, steps=20, config=root / "config.json",
                                    strategy_mode="adaptive")
            with self.assertRaises(ValueError):  # nothing learned yet
                learningplan.grow(home, layers=2, width=32)
            learningplan.command(home, "run")
            done = learningplan.run(home, max_seconds=600)
            self.assertEqual(len(done["rounds"]), 1)
            self.assertTrue(done["rounds"][0]["accepted"])
            # Only the calibrated candidate of an accepted round stays (takeover check).
            self.assertEqual([path.name for path in (home / "rounds").rglob("*.pt")],
                             ["calibrated.pt"] * int(done["rounds"][0]["accepted"]))
            metrics = [json.loads(line) for path in (home / "rounds").rglob("metrics.jsonl")
                       for line in path.read_text().splitlines()]
            self.assertIsInstance(metrics[-1]["recall"]["exact"], int)  # counted for the choice
            old_plan = learningplan.plan_at(home)
            live = home / done["rounds"][0]["bundle"]
            for layers, width in ((1, 16), (0, 16), (2, 20), (9, 32), (2, 400)):
                with self.assertRaises(ValueError):
                    learningplan.grow(home, layers=layers, width=width)
            original = live.read_bytes()
            live.write_bytes(b"changed")
            with self.assertRaises(ValueError):  # pinned by its round record
                learningplan.grow(home, layers=2, width=32)
            live.write_bytes(original)
            state = learningplan.read(home / "state.json")
            state["current"] = "rounds/pending"
            learningplan.write(home / "state.json", state)

            result = learningplan.grow(home, layers=2, width=32)
            new = TINY | {"layers": 2, "width": 32, "heads": 4}
            self.assertEqual(result["config"], new)
            plan = learningplan.plan_at(home)
            self.assertEqual(learningplan.read(home / "config.json"), new)
            self.assertEqual(plan["history_rounds"], 1)
            self.assertEqual(plan["grown_from_sha256"],
                             hashlib.sha256(canonical(old_plan)).hexdigest())
            state = learningplan.read(home / "state.json")
            self.assertEqual(state["rounds"], done["rounds"])
            self.assertEqual((state["current"], state["set_aside"]), (None, ["rounds/pending"]))
            start = learningplan.previous_bundle(home, state, plan)
            self.assertEqual(start, home / plan["start"]["bundle"])
            small, big = load_bundle(live)[0], load_bundle(start)[0]
            tokens = torch.randint(0, 256, (2, 50), generator=torch.Generator().manual_seed(3))
            with torch.no_grad():
                self.assertLess(float((small(tokens) - big(tokens)).abs().max()), 1e-4)
            self.assertEqual(bundle_lineage(start), bundle_lineage(live))

            # config.json mirrors the plan: repaired after a crash, pinned otherwise.
            (home / "config.json").write_text(json.dumps(TINY))
            learningplan.plan_at(home)
            self.assertEqual(learningplan.read(home / "config.json"), new)

            learningplan.extend(home, 1)
            learningplan.command(home, "run")
            after = learningplan.run(home, max_seconds=600)
            self.assertEqual(len(after["rounds"]), 2)
            bundle, _ = load_bundle(home / after["rounds"][1]["bundle"])
            self.assertEqual((bundle.config.layers, bundle.config.width), (2, 32))

            (home / "config.json").write_text(json.dumps(TINY))
            for snapshot in (home / "configs").iterdir():
                snapshot.unlink()
            with self.assertRaises(ValueError):
                learningplan.plan_at(home)


if __name__ == "__main__":
    unittest.main()

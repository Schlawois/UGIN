import copy
import importlib.util
import json
import sqlite3
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest import mock

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch
    from ugin.graphlab import independent_review, propose, search, train_trial
    from ugin.graphmodel import GraphModel, Limits, describe, load_graph, save_graph
    from ugin.modeldata import file_digest, prepare


@unittest.skipUnless(TORCH, "Optional model training dependency is not installed")
class GraphLaboratoryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.spec = {
            "schema": 1,
            "context": 64,
            "embedding": 8,
            "nodes": [
                {
                    "id": "conv",
                    "op": "causal_conv",
                    "inputs": ["input"],
                    "width": 8,
                    "kernel": 3,
                    "dilation": 2,
                },
                {"id": "recur", "op": "gru", "inputs": ["input"], "width": 8},
                {"id": "merge", "op": "concat", "inputs": ["conv", "recur"]},
                {"id": "attend", "op": "attention", "inputs": ["merge"], "heads": 2},
                {"id": "act", "op": "gelu", "inputs": ["attend"]},
                {"id": "resid", "op": "add", "inputs": ["act", "merge"]},
                {"id": "gate", "op": "silu", "inputs": ["merge"]},
                {"id": "gated", "op": "multiply", "inputs": ["resid", "gate"]},
                {"id": "project", "op": "linear", "inputs": ["gated"], "width": 8},
                {"id": "norm", "op": "rmsnorm", "inputs": ["project"]},
            ],
            "output": "norm",
        }
        self.source = self.root / "source.jsonl"
        self.source.write_text(
            "".join(
                json.dumps(
                    {
                        "domain": "math",
                        "question": f"{i}+1",
                        "answer": str(i + 1),
                        "family": f"graph-test-{i}",
                        "provenance": "synthetic test",
                        "license": "local",
                    }
                )
                + "\n"
                for i in range(100)
            )
        )
        self.data = self.root / "data.sqlite"
        prepare(self.source, self.data, 64)

    def tearDown(self):
        self.temp.cleanup()

    def test_multibranch_graph_is_causal_and_every_parameter_receives_gradients(self):
        model = GraphModel(self.spec)
        description = describe(self.spec)
        self.assertEqual(
            description["parameters"], sum(p.numel() for p in model.parameters())
        )
        self.assertEqual(
            description["shapes"],
            {k: tuple(v.shape) for k, v in model.state_dict().items()},
        )
        tokens = torch.tensor([[256, 10, 11, 12, 13, 14]])
        logits = model(tokens)
        changed = tokens.clone()
        changed[:, 3:] = torch.tensor([70, 71, 72])
        torch.testing.assert_close(
            logits[:, :3], model(changed)[:, :3], rtol=0, atol=1e-7
        )
        logits.square().sum().backward()
        self.assertTrue(
            all(
                p.grad is not None and bool(torch.isfinite(p.grad).all())
                for p in model.parameters()
            )
        )
        self.assertGreater(
            sum(float(p.grad.abs().sum()) for p in model.parameters()), 0
        )

    def test_graph_rejects_cycles_unknown_code_dead_nodes_bad_shapes_and_budgets(self):
        bad_specs = []
        cycle = copy.deepcopy(self.spec)
        cycle["nodes"][0]["inputs"] = ["norm"]
        bad_specs.append(cycle)
        unknown = copy.deepcopy(self.spec)
        unknown["nodes"][0]["op"] = "python"
        bad_specs.append(unknown)
        extra = copy.deepcopy(self.spec)
        extra["nodes"][0]["code"] = "print('not executable')"
        bad_specs.append(extra)
        dead = copy.deepcopy(self.spec)
        dead["output"] = "project"
        bad_specs.append(dead)
        shape = copy.deepcopy(self.spec)
        shape["nodes"][5]["inputs"] = ["act", "input"]
        bad_specs.append(shape)
        boolean = copy.deepcopy(self.spec)
        boolean["embedding"] = True
        bad_specs.append(boolean)
        for spec in bad_specs:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                GraphModel(spec)
        with self.assertRaises(ValueError):
            GraphModel(self.spec, replace(Limits(), max_parameters=100))
        with self.assertRaises(ValueError):
            GraphModel(self.spec, replace(Limits(), max_workspace=100))
        model = GraphModel(self.spec)
        with self.assertRaises(ValueError):
            model(torch.zeros((9, 2), dtype=torch.long))
        with self.assertRaises(ValueError):
            model(torch.zeros((1, 65), dtype=torch.long))
        model.execution_deadline = 0
        with self.assertRaises(TimeoutError):
            model(torch.zeros((1, 2), dtype=torch.long))

    def test_bundle_roundtrip_is_exact_and_rejects_tampered_archive(self):
        model = GraphModel(self.spec).eval()
        output = self.root / "model.ugraph"
        save_graph(model, output, file_digest(self.data), 0)
        restored, metadata = load_graph(output)
        x = torch.tensor([[256, 65, 66]])
        torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)
        self.assertEqual(metadata["initialization"], "own_random")
        with self.assertRaises(FileExistsError):
            save_graph(model, output, file_digest(self.data), 0)
        broken = self.root / "broken.ugraph"
        with zipfile.ZipFile(output) as old, zipfile.ZipFile(broken, "x") as new:
            for item in old.infolist():
                value = old.read(item)
                if item.filename == "metadata.json":
                    altered = json.loads(value)
                    altered["graph"]["embedding"] = 1000000
                    value = json.dumps(altered).encode()
                new.writestr(item.filename, value)
        with self.assertRaises(ValueError):
            load_graph(broken)

    def test_training_does_not_read_sealed_examples_and_independent_review_reloads(
        self,
    ):
        from ugin.modeldata import Dataset

        original_get = Dataset.__getitem__

        def guard(dataset, index):
            self.assertNotEqual(dataset.split, "sealed")
            return original_get(dataset, index)

        trial = self.root / "trial"
        with mock.patch.object(Dataset, "__getitem__", guard):
            report = train_trial(
                self.spec, self.data, trial, steps=3, batch=2, seconds=60
            )
        self.assertEqual(report["steps"], 3)
        self.assertFalse(report["sealed_used_for_training_or_selection"])
        original, _ = load_graph(trial / "initial.ugraph")
        trained, _ = load_graph(trial / "candidate.ugraph")
        self.assertTrue(
            any(
                not torch.equal(a, b)
                for a, b in zip(original.parameters(), trained.parameters())
            )
        )
        review = independent_review(
            trial, self.data, self.root / "review.json", eval_limit=32
        )
        self.assertEqual(review["split"], "sealed")
        self.assertTrue(review["sufficient_coverage"])
        self.assertFalse(review["main_model_activated"])
        with self.assertRaises(FileExistsError):
            independent_review(
                trial, self.data, self.root / "review.json", eval_limit=32
            )
        with (trial / "candidate.ugraph").open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaises(ValueError):
            independent_review(trial, self.data, self.root / "tampered-review.json")

    def test_structural_search_trains_different_model_families_and_selects_validation(
        self,
    ):
        specs = propose(context=64, width=8, count=4, seed=27)
        self.assertEqual(specs, propose(context=64, width=8, count=4, seed=27))
        operations = {spec["nodes"][0]["op"] for spec in specs}
        self.assertEqual(operations, {"attention", "gru", "causal_conv", "linear"})
        result = search(specs, self.data, self.root / "search", steps=1, seconds=60)
        self.assertEqual(len(result["trials"]), 4)
        self.assertTrue(all(row["status"] == "completed" for row in result["trials"]))
        selected = result["selected"]
        self.assertEqual(
            selected["validation_nll"],
            min(row["validation_nll"] for row in result["trials"]),
        )
        self.assertFalse(result["sealed_used_for_selection"])
        self.assertFalse(result["main_model_activated"])

    @unittest.skipUnless(TORCH and torch.cuda.is_available(), "needs a graphics card")
    def test_structural_search_runs_on_the_graphics_card_and_exports(self):
        from ugin.graphlab import export_main

        specs = propose(context=64, width=8, count=2, seed=27)
        result = search(specs, self.data, self.root / "gpu", steps=1, seconds=60, device="cuda")
        self.assertTrue(all(row["status"] == "completed" for row in result["trials"]))
        export_main(self.root / "gpu" / result["selected"]["trial"], self.root / "gpu.npz")

    def test_data_partition_tampering_is_rejected_before_training(self):
        with sqlite3.connect(self.data) as db:
            db.execute(
                "UPDATE samples SET family='wrong-partition-family' WHERE split='sealed'"
            )
        with self.assertRaises(ValueError):
            train_trial(self.spec, self.data, self.root / "invalid", steps=1)
        self.assertFalse((self.root / "invalid").exists())

    def test_lab_candidate_exports_into_shared_model_format(self):
        from ugin.graphlab import export_main
        from ugin.modelbundle import load_bundle

        trial = self.root / "trial-for-export"
        train_trial(self.spec, self.data, trial, steps=1, batch=2, seconds=60)
        output = self.root / "common-model.npz"
        result = export_main(trial, output)
        model, metadata = load_bundle(output)
        original, _ = load_graph(trial / "candidate.ugraph")
        self.assertTrue(model.history_complete)
        self.assertEqual(model.training_history, [file_digest(self.data)])
        self.assertEqual(metadata["config"]["kind"], "graph")
        tokens = torch.tensor([[256, 65, 66]])
        torch.testing.assert_close(model(tokens), original(tokens), rtol=0, atol=0)
        self.assertTrue(result["requires_main_registry_assessment"])
        self.assertFalse(result["main_model_activated"])


if __name__ == "__main__":
    unittest.main()

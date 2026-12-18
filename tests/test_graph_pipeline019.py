import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch
    from ugin.modelbundle import export_bundle, load_bundle
    from ugin.modeldata import file_digest, prepare
    from ugin.modeldeploy import Registry
    from ugin.modelruntime import ModelRuntime
    from ugin.modeltrain import load_checkpoint
    from ugin.modeltypes import build_model, configuration

PROJECT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(TORCH, "Optional training dependency")
class GraphPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.spec = {
            "schema": 1,
            "context": 128,
            "embedding": 8,
            "nodes": [
                {"id": "memory", "op": "gru", "inputs": ["input"], "width": 8},
                {"id": "norm", "op": "rmsnorm", "inputs": ["memory"]},
            ],
            "output": "norm",
        }
        self.config = {"kind": "graph", "context": 128, "spec": self.spec}
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps(self.config))
        self.data, self.audit = self.root / "train.sqlite", self.root / "audit.sqlite"
        for name, target in (("train", self.data), ("audit", self.audit)):
            source = self.root / (name + ".jsonl")
            source.write_text(
                "".join(
                    json.dumps(
                        {
                            "domain": domain,
                            "question": f"Fixture {name} {i}?",
                            "answer": "A",
                            "family": f"graph-{name}-{i}",
                            "provenance": "Technical constant-answer fixture, not general intelligence",
                            "license": "project-owned",
                        }
                    )
                    + "\n"
                    for domain in (
                        "Mathematik",
                        "Logik",
                        "Sprache",
                        "Programmierung",
                        "Physik",
                        "Forschung",
                    )
                    for i in range(60)
                )
            )
            # Questions need unique identities across the declared domains.
            rows = [json.loads(line) for line in source.read_text().splitlines()]
            for row in rows:
                row["question"] = row["domain"] + " " + row["question"]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            prepare(source, target, 128)

    def tearDown(self):
        self.temp.cleanup()

    def train(self, output, steps, resume=None, focus=None):
        args = [
            sys.executable,
            "-m",
            "ugin.modeltrain",
            "train",
            "--config",
            str(self.config_path),
            "--data",
            str(self.data),
            "--output",
            str(output),
            "--steps",
            str(steps),
            "--batch",
            "2",
            "--accumulate",
            "1",
            "--lr",
            "0.02",
            "--warmup",
            "0",
            "--eval-limit",
            "4",
        ]
        if resume:
            args += ["--resume", str(resume)]
        if focus:
            args += ["--focus-domain", focus]
        with (self.root / (output.name + ".log")).open("w") as log:
            subprocess.run(
                args,
                cwd=PROJECT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=90,
            )
        return output / f"step-{steps:09d}.pt"

    def test_graph_uses_shared_training_resume_tensorbundle_and_real_main_gate(self):
        first = self.train(self.root / "first", 40)
        final = self.train(self.root / "resumed", 80, first)
        model, state = load_checkpoint(final, "cpu")
        self.assertEqual(state["step"], 80)
        self.assertTrue(model.history_complete)
        self.assertEqual(model.training_history, [file_digest(self.data)])
        bundle = self.root / "graph.npz"
        export_bundle(model, bundle, file_digest(final))
        restored, metadata = load_bundle(bundle)
        self.assertEqual(metadata["config"], self.config)
        tokens = torch.tensor([[256, 65, 66]])
        torch.testing.assert_close(model(tokens), restored(tokens), rtol=0, atol=0)
        registry = Registry(self.root / "runtime")
        (self.root / "policy.json").write_text(
            json.dumps({"allow_model_promotion": True})
        )
        baseline = PROJECT / "ugin/textseed/model.npz"
        report = registry.assess(
            final,
            self.data,
            self.audit,
            baseline=baseline,
            limit=24,
            seconds=60,
            expected_config=self.config,
            expected_steps=80,
        )
        self.assertTrue(report["passed"], report)
        self.assertEqual(report["config"]["kind"], "graph")
        registry.activate(report["review"])
        runtime = ModelRuntime(
            registry.root, self.root / "scratch", file_digest(baseline)
        )
        text, descriptor = runtime.generate(
            "Fach: Logik\nDu: Noch eine neue Frage?\nUGIN: ", max_new=3
        )
        self.assertEqual(text, "A")
        self.assertEqual(descriptor["config"]["kind"], "graph")
        registry.disable()
        self.assertFalse(runtime.configured)

    def test_graph_context_and_operator_cannot_bypass_closed_family_validation(self):
        bad = self.config | {"context": 64}
        with self.assertRaises(ValueError):
            configuration(bad)
        self.spec["nodes"][0]["op"] = "host_python"
        with self.assertRaises(ValueError):
            build_model(configuration(self.config))

    def test_focus_replay_is_exactly_resumable(self):
        whole = self.train(self.root / "whole-focused", 4, focus="Mathematik")
        first = self.train(self.root / "first-focused", 2, focus="Mathematik")
        resumed = self.train(
            self.root / "resumed-focused", 4, resume=first, focus="Mathematik"
        )
        a, sa = load_checkpoint(whole, "cpu")
        b, sb = load_checkpoint(resumed, "cpu")
        self.assertEqual(sb["settings"]["focus_domain"], "Mathematik")
        for name, value in a.state_dict().items():
            self.assertTrue(torch.equal(value, b.state_dict()[name]), name)
        self.assertTrue(torch.equal(sa["sampler_rng"], sb["sampler_rng"]))


if __name__ == "__main__":
    unittest.main()

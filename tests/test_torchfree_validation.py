"""P0.4: Queue submission and bundle checks must work without torch.

The production USD runs /usr/bin/python3 without torch. These tests run the
real submit/inspect path in a child interpreter where importing torch is
blocked, so they also fail inside environments that do have torch.
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TORCH = importlib.util.find_spec("torch") is not None

CHILD = r"""
import json, sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("torch blocked for torch-free validation")
sys.meta_path.insert(0, Block())
from pathlib import Path
from ugin.modelbundle import shapes
from ugin.modeldata import prepare
from ugin.modelnet import Queue
from ugin.modeltypes import configuration
args = json.loads(sys.argv[1])
root = Path(args["root"])
data = root / "data.sqlite"
if not data.exists():
    prepare(root / "data.jsonl", data, args["transformer"]["context"])
queue = Queue(root / "queue")
result = {}
for name in ("transformer", "graph"):
    config = args[name]
    result[name + "_parameters"] = configuration(config).parameters()
    result[name + "_shapes"] = len(shapes(config, 10**8))
    bundle = args.get(name + "_bundle")
    job = queue.submit(str(data), config, steps=3, initialize_bundle=bundle)
    result[name + "_job"] = job
for name, bad in args["invalid"].items():
    try:
        queue.submit(str(data), bad, steps=3)
    except ValueError:
        result["rejected_" + name] = True
if args.get("mismatch_bundle"):
    try:
        queue.submit(str(data), args["graph"], steps=3,
                     initialize_bundle=args["mismatch_bundle"])
    except ValueError:
        result["rejected_mismatch"] = True
result["torch_loaded"] = any(m == "torch" or m.startswith("torch.") for m in sys.modules)
print(json.dumps(result))
"""

TRANSFORMER = {
    "width": 16,
    "layers": 1,
    "heads": 2,
    "context": 96,
    "expansion": 2,
    "checkpoint_blocks": False,
}
GRAPH = {
    "kind": "graph",
    "context": 96,
    "spec": {
        "schema": 1,
        "context": 96,
        "embedding": 16,
        "nodes": [
            {"id": "mix", "op": "gru", "inputs": ["input"], "width": 16},
            {"id": "norm", "op": "rmsnorm", "inputs": ["mix"]},
        ],
        "output": "norm",
    },
}
INVALID = {
    "odd_heads": dict(TRANSFORMER, heads=3),
    "forward_reference": {
        "kind": "graph",
        "context": 96,
        "spec": dict(
            GRAPH["spec"],
            nodes=[{"id": "a", "op": "rmsnorm", "inputs": ["later"]}],
            output="a",
        ),
    },
    "context_mismatch": dict(GRAPH, context=64),
}


class TorchFreeValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        rows = [
            dict(
                domain="Mathematik",
                question=f"{n}+1?",
                answer=str(n + 1),
                family=f"torchfree-{n}",
                provenance="synthetic test",
                license="local test",
            )
            for n in range(30)
        ]
        (self.root / "data.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )

    def tearDown(self):
        self.temp.cleanup()

    def run_child(self, python, **extra):
        args = dict(
            root=str(self.root), transformer=TRANSFORMER, graph=GRAPH, invalid=INVALID
        )
        args.update(extra)
        env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1")
        done = subprocess.run(
            [python, "-c", CHILD, json.dumps(args)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    def check(self, result):
        self.assertFalse(result["torch_loaded"])
        self.assertGreater(result["transformer_parameters"], 0)
        self.assertGreater(result["graph_shapes"], 3)
        self.assertRegex(result["transformer_job"], r"^[0-9a-f]{32}$")
        self.assertRegex(result["graph_job"], r"^[0-9a-f]{32}$")
        for name in INVALID:
            self.assertTrue(result.get("rejected_" + name), name)

    def test_submit_without_torch_current_interpreter(self):
        self.check(self.run_child(sys.executable))

    @unittest.skipUnless(
        Path("/usr/bin/python3").exists(), "System interpreter not available"
    )
    def test_submit_with_system_python(self):
        self.check(self.run_child("/usr/bin/python3"))

    @unittest.skipUnless(TORCH, "Bundle creation needs the training dependency")
    def test_real_initial_bundles_checked_without_torch(self):
        import torch

        from ugin.modelbundle import export_bundle
        from ugin.modeltypes import build_model, configuration

        torch.manual_seed(5)
        bundles = {}
        for name, config in (("transformer", TRANSFORMER), ("graph", GRAPH)):
            path = self.root / f"{name}.npz"
            export_bundle(build_model(configuration(config)), path, "0" * 64)
            bundles[name + "_bundle"] = str(path)
        result = self.run_child(
            sys.executable, mismatch_bundle=bundles["transformer_bundle"], **bundles
        )
        self.check(result)
        self.assertTrue(result["rejected_mismatch"])

import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import test_cycle_dispatch018 as network_fixtures
import test_modelcycle as fixtures
from ugin.modelcycle import run
from ugin.modeldata import Dataset, file_digest
from ugin.modelworker import measure

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
if TORCH_AVAILABLE:
    import torch
    from ugin.modelcore import Model, ModelConfig
    from ugin.modeltrain import save_checkpoint


@unittest.skipUnless(TORCH_AVAILABLE, "Optional training dependency not installed")
class ReturnedCandidateTests(unittest.TestCase):
    setUp = network_fixtures.DistributedCycleTests.setUp
    tearDown = network_fixtures.DistributedCycleTests.tearDown
    setup_lab = network_fixtures.DistributedCycleTests.setup_lab
    setup_network = network_fixtures.DistributedCycleTests.setup_network
    call = network_fixtures.DistributedCycleTests.call
    approve = network_fixtures.DistributedCycleTests.approve

    def reject_substitution(self, wrong_architecture):
        self.setup_network()
        with patch.object(self.service, "healthy", return_value={}):
            state = run(self.lab, self.registry, distributed=self.bridge)
            attempt = self.lab / state["current"]
            handoff = json.loads((attempt / "dispatch/state.json").read_text())
            self.approve(handoff["request"])
            claim = self.queue.claim("local")
            config = dict(claim["config"])
            step = claim["steps"]
            if wrong_architecture:
                config["width"] *= 2
            else:
                step = 0
            model = Model(ModelConfig(**config))
            data = attempt / "training.sqlite"
            model.training_history = [file_digest(data)]
            model.history_complete = True
            artifact = self.root / "substituted.pt"
            save_checkpoint(
                artifact, model, None, step, file_digest(data), {}, torch.Generator()
            )
            result = (
                self.queue.root
                / "results"
                / f"{claim['id']}-{file_digest(artifact)}.pt"
            )
            result.write_bytes(artifact.read_bytes())
            self.queue.complete(claim["id"], "local", claim["lease"], result.name)
            with self.assertRaisesRegex(RuntimeError, "Stage failed"):
                run(self.lab, self.registry, distributed=self.bridge)
            assessment = (attempt / "assessment.json").read_text()
            self.assertIn("approved architecture or steps", assessment)
            state = json.loads((self.lab / "state.json").read_text())
            self.assertEqual(state["rounds"], [])
            self.assertEqual(state["status"], "awaiting_dispatch")
            self.assertEqual(list(attempt.glob("evaluation-*")), [])
            self.assertFalse((self.registry / "active.json").exists())
            with self.queue.connect() as db:
                self.assertEqual(
                    db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 1
                )

    def test_wrong_architecture_is_rejected_in_sandbox_before_world_evaluation(self):
        self.reject_substitution(True)

    def test_wrong_steps_are_rejected_in_sandbox_before_world_evaluation(self):
        self.reject_substitution(False)


@unittest.skipUnless(TORCH_AVAILABLE, "Optional training dependency not installed")
class CycleEvidenceTests(unittest.TestCase):
    setUp = fixtures.CycleTests.setUp
    tearDown = fixtures.CycleTests.tearDown
    setup_lab = fixtures.CycleTests.setup_lab
    fake = fixtures.CycleTests.fake

    def test_partial_world_evaluation_resumes_same_dispatch_with_fresh_outputs(self):
        self.setup_lab(rounds=1)
        world_calls = []
        attempts = []

        def bridge(args, attempt, stop):
            attempts.append(attempt)
            output = attempt / "run"
            output.mkdir(exist_ok=True)
            (output / "step-000000001.pt").write_bytes(b"fixture")
            return True

        def runner(args, log, stop, seconds):
            if args[0] == "ugin.modeldeploy":
                self.fake(args, log, stop, seconds)
                return
            kind = args[args.index("--kind") + 1]
            world_calls.append(kind)
            if kind == "switch" and world_calls.count("switch") == 1:
                raise TimeoutError("Interruption after completed maze evaluation")
            # Match the real modelworld exclusive creation behavior.
            with Path(args[args.index("--output") + 1]).open("x") as stream:
                json.dump({"solved": 0, "examples": 6}, stream)

        with self.assertRaises(TimeoutError):
            run(self.lab, self.registry, runner, bridge)
        result = run(self.lab, self.registry, runner, bridge)
        self.assertEqual(result["status"], "budget_complete")
        self.assertEqual(len(result["rounds"]), 1)
        self.assertEqual(attempts[0], attempts[1])
        self.assertEqual(len(list(attempts[0].glob("evaluation-*"))), 2)
        for kind, evidence in result["rounds"][0]["world_reports"].items():
            self.assertEqual(
                file_digest(self.lab / evidence["path"]), evidence["sha256"]
            )
            self.assertEqual(
                (self.lab / evidence["path"]).read_bytes(),
                (attempts[0] / f"{kind}-failures.json").read_bytes(),
            )
        evidence = result["rounds"][0]["world_reports"]["maze"]
        (self.lab / evidence["path"]).write_text("{}")
        with self.assertRaisesRegex(ValueError, "evidence changed"):
            run(self.lab, self.registry, runner, bridge)

    def test_audit_requires_exact_bytes_and_explicit_eos(self):
        data = Dataset(self.audit, "validation", 256)
        try:
            model = Model(ModelConfig(**json.loads(self.config.read_text())))
            expected = list(data[0][2]["answer"].encode())
            for suffix, exact in (([], 0), ([256], 0), ([258], 0), ([257], 1)):
                with self.subTest(suffix=suffix), patch.object(
                    model, "generate", return_value=expected + suffix
                ):
                    self.assertEqual(measure(model, data, [0])["exact"], exact)
        finally:
            data.close()


if __name__ == "__main__":
    unittest.main()

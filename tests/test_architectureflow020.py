import importlib.util
import json
import shutil
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from ugin.architectureflow import accept, assess, prepare, read, validate

TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH, "Optional training dependency")
class ArchitectureFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from ugin.graphlab import search
        from ugin.learningplan import initialize
        from ugin.lineage import attach, from_datasets
        from ugin.modelbundle import export_bundle
        from ugin.modelcore import Model, ModelConfig
        from ugin.modeldata import file_digest
        from ugin.modeldata import prepare as prepare_data

        torch.set_num_threads(1)
        cls.fixture = tempfile.TemporaryDirectory(prefix="ugin architecture fixture ")
        root = Path(cls.fixture.name)
        cfg = ModelConfig(width=8, layers=1, heads=2, context=192)
        config_path = root / "config.json"
        config_path.write_text(json.dumps(asdict(cfg)))
        for kind in ("training", "audit"):
            source = root / (kind + ".jsonl")
            source.write_text(
                "".join(
                    json.dumps(
                        {
                            "domain": "Logik",
                            "question": f"Fixture {kind} {n}?",
                            "answer": "A",
                            "family": f"architectureflow-{kind}-{n}",
                            "provenance": "Synthetic constant-answer transport/gate fixture",
                            "license": "project-owned",
                        }
                    )
                    + "\n"
                    for n in range(120)
                )
            )
            prepare_data(source, root / (kind + ".sqlite"), 192)
        home = root / "parent"
        initialize(
            home,
            rounds=2,
            steps=1,
            max_level=1,
            config=config_path,
            strategy_mode="adaptive",
        )
        folder = home / "rounds" / "fixture" / "review"
        folder.mkdir(parents=True)
        shutil.copyfile(root / "training.sqlite", folder.parent / "data.sqlite")
        torch.manual_seed(13)
        parent = Model(cfg)
        attach(parent, from_datasets([root / "training.sqlite"]), True)
        bundle = folder / "model.npz"
        export_bundle(parent, bundle, "1" * 64)
        report = folder / "report.json"
        report.write_text(
            json.dumps(
                {
                    "data_sha256": file_digest(root / "training.sqlite"),
                    "candidate": {"domains": {"Logik": {}}},
                    "fixture": "untrained baseline with conservative dataset exposure",
                }
            )
        )
        cls.record = {
            "bundle": str(bundle.relative_to(home)),
            "bundle_sha256": file_digest(bundle),
            "report": str(report.relative_to(home)),
            "report_sha256": file_digest(report),
            "candidate_sha256": "1" * 64,
        }
        state = read(home / "state.json")
        state["rounds"] = [cls.record]
        (home / "state.json").write_text(json.dumps(state))
        spec = {
            "schema": 1,
            "context": 192,
            "embedding": 8,
            "nodes": [
                {"id": "memory", "op": "gru", "inputs": ["input"], "width": 8},
                {"id": "norm", "op": "rmsnorm", "inputs": ["memory"]},
            ],
            "output": "norm",
        }
        search(
            [spec],
            root / "training.sqlite",
            root / "graphs",
            steps=80,
            lr=0.02,
            batch=2,
            eval_limit=4,
            seconds=90,
        )

    @classmethod
    def tearDownClass(cls):
        cls.fixture.cleanup()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="ugin architecture flow ")
        self.root = Path(self.temporary.name)
        shutil.copytree(self.fixture.name, self.root / "inputs")
        self.inputs = self.root / "inputs"
        self.home = self.inputs / "parent"
        self.flow = self.root / "flow"
        self.registry = self.root / "registry"

    def tearDown(self):
        self.temporary.cleanup()

    def prepare(self, audit=None):
        return prepare(
            self.home,
            self.record,
            self.inputs / "graphs/trial-000",
            audit or self.inputs / "audit.sqlite",
            self.registry,
            self.flow,
        )

    def test_actual_assessment_acceptance_changes_next_learner_without_parent_mutation(
        self,
    ):
        from ugin.learningplan import plan_at, prepare_round, previous_bundle
        from ugin.modelbundle import load_bundle
        from ugin.modeltrain import load_checkpoint
        from ugin.trainservice import command, latest, run

        before = {
            str(p.relative_to(self.home)): p.read_bytes()
            for p in self.home.rglob("*")
            if p.is_file()
        }
        self.prepare()
        state = assess(self.flow, limit=24, seconds=60)
        self.assertEqual(
            state["phase"], "reviewed", read(self.flow / state["assessment"])
        )
        self.assertFalse((self.registry / "active.json").exists())
        branch = self.root / "new-architecture"
        from ugin.architectureflow import write

        def interrupt_commit(path, value):
            if path == self.flow / "state.json" and value["phase"] == "accepted":
                raise OSError("simulated publication/state-commit interruption")
            write(path, value)

        with (
            patch("ugin.architectureflow.write", side_effect=interrupt_commit),
            self.assertRaisesRegex(OSError, "simulated"),
        ):
            accept(self.flow, branch, rounds=1, steps=1)
        self.assertTrue((branch / "initial.npz").is_file())
        accepted = accept(self.flow, branch, rounds=1, steps=1)
        self.assertEqual(accepted["phase"], "accepted")
        self.assertEqual(read(branch / "request.json")["desired"], "stop")
        plan = plan_at(branch)
        initializer = previous_bundle(branch, read(branch / "state.json"), plan)
        model, _ = load_bundle(initializer)
        self.assertEqual(model.config.kind, "graph")
        self.assertEqual(read(branch / "config.json")["kind"], "graph")
        self.assertEqual(accept(self.flow, branch, rounds=1, steps=1), accepted)
        # An explicitly started technical test proves the next trainer uses the
        # selected graph; acceptance alone above left the owner request stopped.
        next_round = prepare_round(branch, read(branch / "state.json"), plan)
        self.assertEqual(
            read(next_round / "training/plan.json")["initialize_sha256"],
            plan["initialize_sha256"],
        )
        command(next_round / "training", "run")
        result = run(next_round / "training", max_seconds=60)
        self.assertEqual(result["state"], "completed", result)
        next_model, next_state = load_checkpoint(
            latest(next_round / "training")[1], "cpu"
        )
        self.assertEqual(next_model.config.kind, "graph")
        self.assertEqual(next_state["step"], 1)
        self.assertEqual(
            before,
            {
                str(p.relative_to(self.home)): p.read_bytes()
                for p in self.home.rglob("*")
                if p.is_file()
            },
        )
        self.assertFalse((self.registry / "active.json").exists())

    def test_old_reference_families_and_unrecorded_parent_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "exposed"):
            self.prepare(self.inputs / "training.sqlite")
        self.assertFalse(self.flow.exists())
        with self.assertRaisesRegex(ValueError, "recorded"):
            prepare(
                self.home,
                self.record | {"candidate_sha256": "2" * 64},
                self.inputs / "graphs/trial-000",
                self.inputs / "audit.sqlite",
                self.registry,
                self.flow,
            )

    def test_selected_graph_and_frozen_evidence_cannot_be_replaced(self):
        search = self.inputs / "graphs/search-report.json"
        value = read(search)
        value["selected"]["trial"] = "trial-999"
        search.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "selected"):
            self.prepare()
        value["selected"]["trial"] = "trial-000"
        search.write_text(json.dumps(value))
        self.prepare()
        (self.flow / "parent.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Frozen"):
            validate(self.flow)
        with self.assertRaises(ValueError):
            accept(self.flow, self.root / "not-created")

    def test_existing_outputs_and_unreviewed_acceptance_do_not_overwrite(self):
        self.prepare()
        with self.assertRaises(FileExistsError):
            self.prepare()
        branch = self.root / "existing"
        branch.mkdir()
        (branch / "keep").write_text("unchanged")
        with self.assertRaisesRegex(ValueError, "pass independent"):
            accept(self.flow, branch)
        self.assertEqual((branch / "keep").read_text(), "unchanged")

    def test_recorded_selection_cannot_escape_its_exploration(self):
        from ugin.modeldata import file_digest

        exploration = self.home / "rounds/fixture/exploration"
        exploration.mkdir()
        graphs = exploration / "graphs"
        shutil.copytree(self.inputs / "graphs", graphs)
        report = exploration / "report.json"
        search = read(graphs / "search-report.json")

        def record_selection(value):
            report.write_text(json.dumps({"architecture_search": value}))
            record = self.record | {
                "exploration_report": str(report.relative_to(self.home)),
                "exploration_report_sha256": file_digest(report),
            }
            state = read(self.home / "state.json")
            state["rounds"] = [record]
            (self.home / "state.json").write_text(json.dumps(state))
            return record

        def attempt(record, path):
            return prepare(
                self.home,
                record,
                path,
                self.inputs / "audit.sqlite",
                self.registry,
                self.flow,
            )

        record = record_selection(search)
        with self.assertRaisesRegex(ValueError, "escaped"):
            attempt(record, self.inputs / "graphs/trial-000")
        with self.assertRaisesRegex(ValueError, "direct"):
            attempt(record, graphs / "../graphs/trial-000")
        malicious = dict(
            search, selected=dict(search["selected"], trial="../trial-000")
        )
        record = record_selection(malicious)
        with self.assertRaisesRegex(ValueError, "plain trial name"):
            attempt(record, self.inputs / "graphs/trial-000")
        record = record_selection(search)
        preserved = exploration / "saved-graphs"
        graphs.rename(preserved)
        graphs.symlink_to(self.inputs / "graphs", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "escaped"):
            attempt(record, graphs / "trial-000")
        graphs.unlink()
        preserved.rename(graphs)
        changed = dict(search, selection_split="sealed")
        (graphs / "search-report.json").write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "differs"):
            attempt(record, graphs / "trial-000")
        (graphs / "search-report.json").write_text(json.dumps(search))
        self.assertFalse(self.flow.exists())
        attempt(record, graphs / "trial-000")
        self.assertEqual(
            validate(self.flow)["artifacts"]["exploration-review.json"],
            record["exploration_report_sha256"],
        )

    def test_failed_comparison_is_persistent_and_cannot_be_accepted(self):
        self.prepare()
        from ugin.modeldeploy import Registry

        original = Registry.assess

        def reject(registry, *args, **kwargs):
            report = original(registry, *args, **kwargs)
            return report | {"passed": False}

        with patch.object(Registry, "assess", reject):
            state = assess(self.flow, limit=24, seconds=60)
        self.assertEqual(state["phase"], "rejected")
        self.assertEqual(assess(self.flow), state)
        with self.assertRaisesRegex(ValueError, "pass independent"):
            accept(self.flow, self.root / "rejected-branch")
        self.assertFalse((self.root / "rejected-branch").exists())


if __name__ == "__main__":
    unittest.main()

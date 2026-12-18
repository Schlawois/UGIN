"""Long actual warm-start chains retain every source and old audit exclusions."""

import argparse
import importlib.util
import json
import tempfile
import unittest
import zipfile
from dataclasses import asdict
from pathlib import Path

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch

    from ugin import lineage
    from ugin.modelbundle import (
        bundle_lineage,
        export_bundle,
        inspect_bundle,
        load_bundle,
    )
    from ugin.modelcore import Model, ModelConfig
    from ugin.modeldata import file_digest, prepare, split_for
    from ugin.modeldeploy import Registry
    from ugin.modeltrain import load_checkpoint, save_checkpoint, train

PROJECT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(TORCH, "Optional model training dependency is not installed")
class LongLineageTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = ModelConfig(
            width=8, layers=1, heads=1, context=128, checkpoint_blocks=False
        )
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps(asdict(self.config)))

    def tearDown(self):
        self.temp.cleanup()

    def data(self, name, leaked_family=None):
        rows = []
        domains = (
            "Mathematik",
            "Physik",
            "Sprache",
            "Logik",
            "Forschung",
            "Programmierung",
        )
        for index in range(60):
            rows.append(
                {
                    "domain": domains[index % len(domains)],
                    "question": f"{name} Q{index}?",
                    "answer": "A",
                    "family": f"{name}-family-{index}",
                    "provenance": "technical synthetic fixture",
                    "license": "project-owned",
                }
            )
        if leaked_family:
            rows[0]["family"] = leaked_family
        source = self.root / (name + ".jsonl")
        source.write_text("".join(json.dumps(row) + "\n" for row in rows))
        data = self.root / (name + ".sqlite")
        prepare(source, data, 128)
        return data, rows

    def test_34_real_training_datasets_preserve_exact_ancestry_and_reject_ancient_audit(
        self,
    ):
        previous = None
        hashes, families = [], set()
        earliest = None
        for index in range(34):
            data, rows = self.data(f"round{index}")
            if earliest is None:
                earliest = next(
                    row["family"]
                    for row in rows
                    if split_for(row["family"]) == "validation"
                )
            hashes.append(file_digest(data))
            families.update(row["family"] for row in rows)
            output = self.root / f"training{index}"
            args = argparse.Namespace(
                config=str(self.config_path),
                data=str(data),
                output=str(output),
                device="cpu",
                precision="float32",
                steps=1,
                batch=1,
                accumulate=1,
                lr=0.001,
                warmup=0,
                seed=13,
                eval_every=1,
                eval_limit=1,
                resume=None,
                initialize=None,
                initialize_bundle=str(previous) if previous else None,
            )
            train(args)
            checkpoint = output / "step-000000001.pt"
            model, state = load_checkpoint(checkpoint, "cpu")
            self.assertEqual(state["schema"], 2)
            self.assertEqual(model.training_history, hashes)
            self.assertTrue(model.history_complete)
            parent_bundle = previous
            previous = self.root / f"round{index}.npz"
            export_bundle(model, previous, file_digest(checkpoint))
        metadata, _ = inspect_bundle(previous)
        self.assertEqual(metadata["schema"], 3)
        self.assertEqual(metadata["training_history"], hashes)
        self.assertEqual(metadata["lineage"]["datasets"], 34)
        self.assertEqual(metadata["lineage"]["families"], len(families))
        self.assertTrue(metadata["lineage"]["families_complete"])
        with zipfile.ZipFile(previous) as archive:
            raw_meta = json.loads(archive.read("metadata.json"))
            self.assertNotIn("training_history", raw_meta)
            self.assertLess(archive.getinfo("metadata.json").file_size, 32768)
            self.assertEqual(
                archive.getinfo("lineage.bin").compress_type, zipfile.ZIP_STORED
            )
        restored, _ = load_bundle(previous)
        self.assertEqual(restored.training_lineage, model.training_lineage)
        parent, _ = load_bundle(parent_bundle)
        self.assertEqual(
            lineage.verify_extension(restored, data, parent), model.training_lineage
        )
        with self.assertRaisesRegex(ValueError, "Audit family"):
            lineage.ensure_unseen(model.training_lineage, [earliest])
        # A worker cannot erase 33 previous datasets by providing a clean report.
        lineage.attach(restored, lineage.from_datasets([data]))
        with self.assertRaisesRegex(ValueError, "trusted initializer"):
            lineage.verify_extension(restored, data, parent)
        audit, _ = self.data("fresh-audit")
        registry = Registry(self.root / "registry")
        report = registry.assess(
            checkpoint,
            data,
            audit,
            baseline=PROJECT / "ugin/textseed/model.npz",
            initializer_bundle=parent_bundle,
            limit=24,
            seconds=60,
        )
        self.assertEqual(report["lineage"]["datasets"], 34)
        self.assertEqual(report["initializer_sha256"], file_digest(parent_bundle))
        self.assertTrue(report["audit_families_not_disclosed"])
        poisoned, _ = self.data("poisoned-audit", leaked_family=earliest)
        with self.assertRaisesRegex(RuntimeError, "Audit family"):
            registry.assess(
                checkpoint,
                data,
                poisoned,
                baseline=PROJECT / "ugin/textseed/model.npz",
                initializer_bundle=parent_bundle,
                limit=256,
                seconds=60,
            )
        # Reference-parent comparison must also exclude the parent's old families,
        # even when the new architecture candidate has its own fresh lineage.
        fresh = Model(self.config)
        lineage.attach(fresh, lineage.from_datasets([data]))
        fresh_checkpoint = self.root / "fresh.pt"
        save_checkpoint(
            fresh_checkpoint, fresh, None, 0, file_digest(data), {}, torch.Generator()
        )
        with self.assertRaisesRegex(RuntimeError, "Audit family"):
            registry.assess(
                fresh_checkpoint,
                data,
                poisoned,
                reference_baseline=previous,
                limit=256,
                seconds=60,
            )

    def test_legacy_bootstrap_needs_all_matching_sources_and_preserves_unknown_status(
        self,
    ):
        first, _ = self.data("old")
        second, _ = self.data("new")
        old = Model(self.config)
        old.training_history = [file_digest(first), file_digest(second)]
        old.history_complete = True
        source = self.root / "legacy.npz"
        export_bundle(old, source, "a" * 64)
        self.assertEqual(inspect_bundle(source)[0]["schema"], 2)
        self.assertFalse(lineage.summary(bundle_lineage(source))["families_complete"])
        with self.assertRaisesRegex(ValueError, "All matching"):
            lineage.bootstrap_bundle(source, [second], self.root / "missing.npz")
        summary = lineage.bootstrap_bundle(
            source, [second, first], self.root / "upgraded.npz"
        )
        self.assertTrue(summary["families_complete"])
        upgraded, _ = load_bundle(self.root / "upgraded.npz")
        self.assertEqual(upgraded.training_history, old.training_history)
        for a, b in zip(old.parameters(), upgraded.parameters()):
            self.assertTrue(torch.equal(a, b))
        old.history_complete = False
        unknown = self.root / "unknown.npz"
        export_bundle(old, unknown, "b" * 64)
        with self.assertRaisesRegex(ValueError, "Unknown legacy"):
            lineage.bootstrap_bundle(unknown, [first, second], self.root / "forged.npz")

    def test_binary_parser_limits_duplicate_sources_roots_and_missing_evidence(self):
        oversized = lineage.HEADER.pack(lineage.MAGIC, 1, lineage.MAX_DATASETS + 1, 0)
        with self.assertRaises(ValueError):
            lineage.parse(oversized)
        with self.assertRaises(ValueError):
            lineage.encode((b"a" * 32, b"a" * 32), (), True)
        with self.assertRaises(ValueError):
            lineage.encode((), (b"b" * 32, b"a" * 32), True)
        with self.assertRaises(ValueError):
            lineage.ensure_unseen(lineage.legacy(["a" * 64], True), ["old-family"])
        data, _ = self.data("rootcheck")
        model = Model(self.config)
        lineage.attach(model, lineage.from_datasets([data]))
        source = self.root / "good.npz"
        export_bundle(model, source, "a" * 64)
        for kind in ("root", "missing", "compressed"):
            broken = self.root / f"bad-{kind}.npz"
            with zipfile.ZipFile(source) as src, zipfile.ZipFile(broken, "x") as dst:
                for item in src.infolist():
                    if item.filename == "lineage.bin" and kind == "missing":
                        continue
                    content = src.read(item)
                    if item.filename == "metadata.json" and kind == "root":
                        meta = json.loads(content)
                        meta["lineage"]["datasets"] += 1
                        content = json.dumps(meta).encode()
                    dst.writestr(
                        item.filename,
                        content,
                        compress_type=(
                            zipfile.ZIP_DEFLATED
                            if kind == "compressed" and item.filename == "lineage.bin"
                            else zipfile.ZIP_STORED
                        ),
                    )
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                inspect_bundle(broken)

    def test_complete_initializer_requires_exact_union_even_if_worker_marks_payload_incomplete(
        self,
    ):
        first, _ = self.data("trusted-parent")
        current, _ = self.data("current-child")
        parent, candidate = Model(self.config), Model(self.config)
        lineage.attach(parent, lineage.from_datasets([first]))
        expected = lineage.extend(parent.training_lineage, current)
        sources, _, _ = lineage.parse(expected)
        _, only_current, _ = lineage.parse(lineage.from_datasets([current]))
        for complete in (True, False):
            lineage.attach(candidate, lineage.encode(sources, only_current, complete))
            with (
                self.subTest(complete=complete),
                self.assertRaisesRegex(ValueError, "trusted initializer"),
            ):
                lineage.verify_extension(candidate, current, parent)
        lineage.attach(candidate, expected)
        self.assertEqual(lineage.verify_extension(candidate, current, parent), expected)


if __name__ == "__main__":
    unittest.main()

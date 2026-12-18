"""P1.2: dynamic RAM/VRAM component management with lossless unloading."""

import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ugin.memorymanager import (
    ComponentManager,
    MemoryBudgetError,
    resident_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
TORCH = importlib.util.find_spec("torch") is not None


class ManagerPolicyTests(unittest.TestCase):
    def test_budgets_cannot_exceed_existing_limits(self):
        with self.assertRaises(ValueError):
            ComponentManager(ram_fraction=0.6)
        from ugin.resourceguard import hardware

        with self.assertRaises(ValueError):
            ComponentManager(ram_budget=int(hardware()["ram_bytes"] * 0.51))
        # Above the 85 % allocator fraction (0 when no CUDA device is visible).
        with self.assertRaises(ValueError):
            ComponentManager(ram_budget=1024, vram_budget=ComponentManager._vram_limit() + 1)

    def test_resident_text_model_is_counted_and_never_unloaded(self):
        from ugin.textbrain import TextBrain

        brain = TextBrain.decode((ROOT / "ugin/textseed/model.npz").read_bytes())
        size = sum(int(a.nbytes) for table in (brain.weights, brain.m, brain.v)
                   for a in table.values())
        holder = {"brain": brain}
        manager = ComponentManager(ram_budget=size + 8_000_000)
        manager.register_resident(
            "text-learner", lambda: [holder["brain"].weights, holder["brain"].m,
                                     holder["brain"].v])
        manager.register("big", lambda: np.zeros(1_000_000), estimate={"cpu": 8_000_000})
        manager.register("bigger", lambda: np.zeros(1_000_001), estimate={"cpu": 8_000_008})
        self.assertEqual(manager.status()["components"]["text-learner"]["bytes"]["cpu"], size)
        with manager.use("big"):  # fits next to the resident model
            pass
        with self.assertRaises(MemoryBudgetError):  # only the rest of the budget is free
            with manager.use("bigger"):
                pass
        manager.unload_all()
        manager.release_idle(0)
        status = manager.status()
        self.assertTrue(status["components"]["text-learner"]["loaded"])
        self.assertEqual(status["resident"]["cpu"], size)
        holder["brain"] = brain.clone()  # the learner swapped in another model
        self.assertEqual(manager.status()["resident"]["cpu"], size)

    def test_lru_eviction_pinning_and_budget_error(self):
        manager = ComponentManager(ram_budget=3 * 8_000_000)
        loads = []
        for name in "abcd":
            manager.register(
                name,
                lambda name=name: loads.append(name) or np.zeros(1_000_000),
                estimate={"cpu": 8_000_000},
            )
        with manager.use("a"), manager.use("b"), manager.use("c"):
            # Three pinned arrays fill the budget; a fourth cannot be loaded.
            with self.assertRaises(MemoryBudgetError):
                with manager.use("d"):
                    pass
            self.assertTrue(all(manager.status()["components"][n]["loaded"] for n in "abc"))
        # Nested blocks exit c, b, a: c is now the least recently used.
        with manager.use("d"):
            pass
        status = manager.status()["components"]
        self.assertFalse(status["c"]["loaded"])
        self.assertTrue(status["a"]["loaded"] and status["d"]["loaded"])
        with manager.use("c") as value:
            self.assertEqual(value.shape, (1_000_000,))
        self.assertEqual(loads.count("c"), 2)

    def test_pinned_component_is_never_unloaded(self):
        manager = ComponentManager(ram_budget=10_000_000)
        manager.register("x", lambda: np.ones(10))
        with manager.use("x"):
            with self.assertRaises(MemoryBudgetError):
                manager.unload("x")
        manager.unload("x")
        self.assertFalse(manager.status()["components"]["x"]["loaded"])

    def test_failed_save_keeps_state_resident_and_dirty(self):
        saved = []

        def saver(value):
            if not saved:
                saved.append("failed")
                raise OSError("disk full during unload")
            saved.append(value.copy())

        manager = ComponentManager(ram_budget=10_000_000)
        manager.register("state", lambda: np.zeros(4), saver=saver)
        with manager.use("state", modify=True) as value:
            value += 7
        with self.assertRaises(OSError):
            manager.unload("state")
        component = manager.status()["components"]["state"]
        self.assertTrue(component["loaded"] and component["dirty"])
        manager.unload("state")
        self.assertEqual(saved[-1].tolist(), [7, 7, 7, 7])

    def test_unsaved_state_without_saver_is_not_dropped(self):
        manager = ComponentManager(ram_budget=10_000_000)
        manager.register("volatile", lambda: np.zeros(4))
        with manager.use("volatile", modify=True):
            pass
        with self.assertRaises(MemoryBudgetError):
            manager.unload("volatile")

    def test_measured_rss_drops_after_unload(self):
        manager = ComponentManager(ram_budget=400_000_000)
        manager.register("big", lambda: np.ones(40_000_000))  # 320 MB
        before = resident_bytes()
        with manager.use("big") as value:
            self.assertEqual(float(value[-1]), 1.0)
        del value  # a reference held by a caller would keep the memory alive
        loaded = resident_bytes()
        manager.unload("big")
        after = resident_bytes()
        self.assertGreater(loaded - before, 250_000_000)
        self.assertGreater(loaded - after, 250_000_000)

    @unittest.skipUnless(TORCH, "weak-referenceable tensor type")
    def test_held_reference_is_reported_not_claimed_released(self):
        import torch

        manager = ComponentManager(ram_budget=100_000_000)
        manager.register("t", lambda: torch.ones(1000))
        with manager.use("t") as held:
            pass
        manager.unload("t")
        self.assertFalse(manager.events[-1]["released"])
        del held
        with manager.use("t"):
            pass
        manager.unload("t")
        self.assertTrue(manager.events[-1]["released"])

    def test_failed_modification_is_discarded_not_saved(self):
        saved, loads = [], []
        manager = ComponentManager(ram_budget=10_000_000)
        manager.register(
            "state",
            lambda: loads.append(1) or np.zeros(4),
            saver=lambda value: saved.append(value.copy()),
        )
        with self.assertRaises(RuntimeError):
            with manager.use("state", modify=True) as value:
                value += 5  # half-done update
                raise RuntimeError("update failed mid-step")
        status = manager.status()["components"]["state"]
        self.assertFalse(status["loaded"])
        self.assertFalse(status["dirty"])
        self.assertEqual(saved, [])
        self.assertEqual(manager.events[-1]["event"], "discard_after_error")
        with manager.use("state") as value:
            self.assertEqual(value.tolist(), [0, 0, 0, 0])  # last consistent state
        self.assertEqual(len(loads), 2)

    def test_nested_failed_modification_is_never_saved(self):
        saved = []
        manager = ComponentManager(ram_budget=10_000_000)
        manager.register("s", lambda: np.zeros(4), saver=lambda v: saved.append(v.copy()))
        with manager.use("s"):
            with self.assertRaises(RuntimeError):
                with manager.use("s", modify=True) as value:
                    value += 5
                    raise RuntimeError("failed mid-update")
            with self.assertRaises(MemoryBudgetError):
                manager.save("s")  # poisoned: refuses to persist
        self.assertEqual(saved, [])
        self.assertFalse(manager.status()["components"]["s"]["loaded"])
        with manager.use("s") as value:
            self.assertEqual(value.tolist(), [0, 0, 0, 0])

    def test_failure_without_saver_keeps_state(self):
        manager = ComponentManager(ram_budget=10_000_000)
        manager.register("volatile", lambda: np.zeros(4))
        with manager.use("volatile", modify=True) as value:
            value += 1
        with self.assertRaises(RuntimeError):
            with manager.use("volatile", modify=True) as value:
                value += 1
                raise RuntimeError("failed")
        with manager.use("volatile") as value:
            self.assertEqual(value.tolist(), [2, 2, 2, 2])  # not silently dropped
        with self.assertRaises(MemoryBudgetError):
            manager.unload("volatile")

    def test_semantic_index_unloads_without_losing_notes(self):
        from ugin.semantic import SemanticMemory
        from ugin.store import Store

        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "memory.sqlite")
            memory = SemanticMemory(store)
            memory.add("Der Rhein fließt durch Basel und Köln")
            memory.add("Primzahlen haben genau zwei Teiler")
            first = memory.search("Teiler einer Primzahl")
            self.assertIsNotNone(memory.signature)
            memory.unload_index()
            self.assertIsNone(memory.signature)
            self.assertEqual(memory.search("Teiler einer Primzahl"), first)


@unittest.skipUnless(TORCH, "Optional training dependency")
class TrainingSessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_two_configurations_alternate_with_exact_resume(self):
        from ugin.memorydemo import run

        report = run(self.root / "demo", cycles=2, steps=2)
        self.assertTrue(report["never_both_resident"])
        self.assertTrue(all(report["unloads_released"]))
        self.assertTrue(all(v["logits_identical"] for v in report["reload"].values()))
        self.assertTrue(all(report["identical_continuation_vs_uninterrupted"].values()))
        self.assertGreaterEqual(min(report["loads"].values()), 3)
        evictions = [
            t for t in report["rss_transitions"] if t["managed_delta_bytes"] < -20_000_000
        ]
        self.assertTrue(evictions)
        for transition in evictions:
            # The evicted transformer's memory really leaves the process.
            self.assertLess(
                transition["rss_delta_bytes"], transition["managed_delta_bytes"] * 0.5
            )

    def test_hard_kill_resumes_from_last_saved_state_exactly(self):
        script = r"""
import json, sys, time
from pathlib import Path
from ugin.memorymanager import ComponentManager, register_session
from ugin.memorydemo import GRAPH, SETTINGS, datasets
root = Path(sys.argv[1])
data = datasets(root)
manager = ComponentManager(ram_budget=200_000_000)
register_session(manager, "g", root / "session", GRAPH, data["logic"], SETTINGS)
while True:
    with manager.use("g", modify=True) as session:
        session.train_steps(1)
        step = session.step_count
    if step % 2 == 0:
        manager.save("g")
        print(json.dumps({"saved": step}), flush=True)
"""
        env = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1")
        child = subprocess.Popen(
            [sys.executable, "-c", script, str(self.root)],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            text=True,
        )
        saved = 0
        deadline = time.monotonic() + 120
        try:
            while saved < 4 and time.monotonic() < deadline:
                line = child.stdout.readline()
                if line:
                    saved = json.loads(line)["saved"]
        finally:
            child.send_signal(signal.SIGKILL)
            child.wait(10)
        self.assertGreaterEqual(saved, 4)
        from ugin.memorydemo import GRAPH, SETTINGS, datasets, identical
        from ugin.memorymanager import TrainingSession

        resumed = TrainingSession.load(self.root / "session")
        pointer = json.loads((self.root / "session" / "latest.json").read_text())
        self.assertEqual(pointer["checkpoint"], f"step-{resumed.step_count:09d}.pt")
        reached = resumed.step_count
        resumed.train_steps(3)
        data = datasets(self.root)
        reference = TrainingSession.create(GRAPH, data["logic"], SETTINGS)
        reference.train_steps(reached + 3)
        self.assertTrue(identical(reference, resumed))

    def test_interrupted_checkpoint_write_keeps_previous_state(self):
        from ugin import modeltrain
        from ugin.memorydemo import GRAPH, SETTINGS, datasets
        from ugin.memorymanager import TrainingSession, register_session

        data = datasets(self.root)
        manager = ComponentManager(ram_budget=200_000_000)
        register_session(manager, "g", self.root / "s", GRAPH, data["logic"], SETTINGS)
        with manager.use("g", modify=True) as session:
            session.train_steps(2)
        manager.save("g")
        with manager.use("g", modify=True) as session:
            session.train_steps(2)

        class Crash(BaseException):
            pass

        with patch.object(modeltrain.torch, "save", side_effect=Crash()):
            with self.assertRaises(Crash):
                manager.unload("g")
        self.assertTrue(manager.status()["components"]["g"]["dirty"])
        self.assertEqual(TrainingSession.load(self.root / "s").step_count, 2)
        self.assertFalse(list((self.root / "s").glob("*.tmp")))
        manager.unload("g")
        self.assertEqual(TrainingSession.load(self.root / "s").step_count, 4)


CUDA = TORCH and __import__("torch").cuda.is_available()


@unittest.skipUnless(CUDA, "CUDA device required")
class CudaTrainingSessionTests(unittest.TestCase):
    def test_two_configurations_alternate_in_vram_with_exact_resume(self):
        from ugin.memorydemo import run

        with tempfile.TemporaryDirectory() as folder:
            report = run(Path(folder) / "demo", cycles=2, steps=2, device="cuda")
        self.assertEqual(report["budget_kind"], "vram")
        self.assertTrue(report["never_both_resident"])
        self.assertTrue(all(report["unloads_released"]))
        self.assertTrue(all(v["logits_identical"] for v in report["reload"].values()))
        self.assertTrue(all(report["identical_continuation_vs_uninterrupted"].values()))
        evictions = [
            t for t in report["rss_transitions"] if t["managed_delta_bytes"] < -20_000_000
        ]
        self.assertTrue(evictions)
        for transition in evictions:
            # The evicted model's tensors really leave the GPU allocator.
            self.assertLess(
                transition["cuda_allocated_delta_bytes"],
                transition["managed_delta_bytes"] * 0.5,
            )
        # cuBLAS workspaces are released with the last CUDA component.
        self.assertEqual(report["cuda_allocated_after_unload_all_bytes"], 0)

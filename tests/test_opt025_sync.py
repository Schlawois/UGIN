"""P2-A1: GPU worker processes sleep instead of spinning while they wait for
the device (CUDA blocking sync), set before their first CUDA context."""

import argparse
import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch

    from ugin import graphlab, lessonworker, modelcore, modeltrain
    from ugin.modelcore import ModelConfig
    from ugin.modeldata import prepare

ROOT = Path(__file__).resolve().parents[1]
CUDA = TORCH and torch.cuda.is_available()


class FakeLibrary:
    """ctypes.CDLL stand-in: every call is recorded and returns its code."""

    def __init__(self, calls, codes=None):
        self.calls, self.codes = calls, codes or {}

    def __getattr__(self, name):
        if name.startswith("cuDevicePrimaryCtxSetFlags_v2") and "no_v2" in self.codes:
            raise AttributeError(name)

        def call(*args):
            self.calls.append(name)
            return self.codes.get(name, 0)

        return call


@unittest.skipUnless(TORCH, "Optional model training dependency is not installed")
class BlockingSyncHelperTests(unittest.TestCase):
    def libraries(self, missing=(), codes=None):
        calls = []

        def load(name):
            if name in missing:
                raise OSError(name)
            calls.append(name)
            return FakeLibrary(calls, codes)

        return calls, mock.patch.object(modelcore.ctypes, "CDLL", side_effect=load)

    def helper(self, device="cuda"):
        stderr = io.StringIO()
        with (
            mock.patch.object(torch.cuda, "is_initialized", return_value=False),
            contextlib.redirect_stderr(stderr),
        ):
            return modelcore.cuda_blocking_sync(device), stderr.getvalue()

    def test_cpu_windows_switched_off_or_initialised_do_nothing(self):
        calls, cdll = self.libraries()
        with cdll:
            self.assertEqual(self.helper("cpu"), (False, ""))
            self.assertEqual(self.helper(torch.device("cpu")), (False, ""))
            with mock.patch.object(modelcore.sys, "platform", "win32"):
                self.assertEqual(self.helper(), (False, ""))
            with mock.patch.object(modelcore, "BLOCKING_SYNC", False):
                self.assertEqual(self.helper(), (False, ""))
            with mock.patch.object(torch.cuda, "is_initialized", return_value=True):
                self.assertFalse(modelcore.cuda_blocking_sync("cuda"))
        self.assertEqual(calls, [])

    def test_driver_sets_the_primary_context_flag(self):
        calls, cdll = self.libraries()
        with cdll:
            self.assertEqual(self.helper("cuda:1"), (True, ""))
        self.assertEqual(calls, ["libcuda.so.1", "cuInit", "cuDeviceGet",
                                 "cuDevicePrimaryCtxSetFlags_v2"])
        calls, cdll = self.libraries(codes={"no_v2": 1})
        with cdll:
            self.assertEqual(self.helper(), (True, ""))
        self.assertEqual(calls[-1], "cuDevicePrimaryCtxSetFlags")

    def test_a_driver_error_keeps_the_spin_and_says_so_once(self):
        calls, cdll = self.libraries(codes={"cuDeviceGet": 101})
        with cdll:
            done, message = self.helper()
        self.assertFalse(done)
        self.assertEqual(message.count("\n"), 1)
        self.assertIn("driver error 101", message)
        self.assertEqual(calls, ["libcuda.so.1", "cuInit", "cuDeviceGet"])  # stops there

    def test_runtime_fallback_and_missing_libraries(self):
        calls, cdll = self.libraries(missing=("libcuda.so.1",))
        with cdll:
            self.assertEqual(self.helper(), (True, ""))
        self.assertEqual(calls, ["libcudart.so.12", "cudaSetDevice", "cudaSetDeviceFlags"])
        calls, cdll = self.libraries(missing=("libcuda.so.1",),
                                     codes={"cudaSetDeviceFlags": 708})
        with cdll:
            done, message = self.helper()
        self.assertFalse(done)
        self.assertIn("runtime error 708", message)
        calls, cdll = self.libraries(missing=("libcuda.so.1", "libcudart.so.12"))
        with cdll:
            self.assertEqual(self.helper(), (False, ""))

    def test_importing_the_workers_touches_no_cuda_library(self):
        script = textwrap.dedent("""
            import ctypes, importlib, sys
            import torch
            loaded = []
            real = ctypes.CDLL
            ctypes.CDLL = lambda name, *a, **k: loaded.append(name) or real(name, *a, **k)
            for name in ("modelcore", "modeltrain", "lessonworker", "graphlab"):
                importlib.import_module("ugin." + name)
            print([n for n in loaded if "cuda" in str(n)], torch.cuda.is_initialized())
        """)
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                                cwd=ROOT, check=True)
        self.assertEqual(result.stdout.strip(), "[] False")


def write_data(root, context=96):
    rows = [dict(domain="Mathematik", question=f"{n}+1?", answer=str(n + 1),
                 family=f"sync-{n}", provenance="synthetic test", license="local test")
            for n in range(40)]
    source = root / "data.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    data = root / "data.sqlite"
    prepare(source, data, context)
    return data


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = write_data(self.root)
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps(asdict(ModelConfig(
            width=16, layers=1, heads=2, context=96, checkpoint_blocks=False))))

    def tearDown(self):
        self.temp.cleanup()


@unittest.skipUnless(TORCH, "Optional model training dependency is not installed")
class CallSiteTests(Fixture):
    """Each GPU entry point asks for the flag before it touches the device."""

    def test_only_the_trainer_asks_before_loading(self):
        seen = []

        def record(device):
            seen.append((torch.device(device), (self.root / "run").exists()))
            return False

        args = argparse.Namespace(
            data=str(self.data), config=str(self.config), output=str(self.root / "run"),
            device="cpu", precision="float32", steps=2, batch=2, accumulate=1, lr=0.001,
            warmup=1, seed=3, eval_every=2, eval_limit=4, resume=None, initialize=None)
        with (
            mock.patch.object(modeltrain, "cuda_blocking_sync", side_effect=record),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            modeltrain.train(args)
            self.assertEqual(seen, [(torch.device("cpu"), False)])
            checkpoint = str(self.root / "run/step-000000002.pt")
            with mock.patch.object(modeltrain, "load_checkpoint",
                                   side_effect=RuntimeError("loaded")):
                for command in ("evaluate", "generate"):
                    with self.assertRaisesRegex(RuntimeError, "loaded"):
                        modeltrain.run_command(argparse.Namespace(
                            command=command, checkpoint=checkpoint, device="cpu"))
        self.assertEqual(len(seen), 1)  # evaluate (~4 % slower with it) and generate do not

    def test_lesson_worker_asks_per_process_and_can_be_switched_off(self):
        argv = ["lessonworker", "calibrate", "--checkpoint", "c.pt", "--data", "d.sqlite",
                "--output", "o.pt", "--device", "cuda"]
        for enabled, expected in ((True, ["cuda"]), (False, [])):
            seen = []
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(lessonworker, "BLOCKING_SYNC", enabled),
                mock.patch.object(lessonworker, "cuda_blocking_sync", side_effect=seen.append),
                mock.patch.object(lessonworker, "calibrate",
                                  side_effect=lambda **a: seen.append("work") or {}),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                lessonworker.main()
            self.assertEqual(seen, expected + ["work"])

    def test_graph_search_asks_only_on_cuda(self):
        spec = graphlab.propose(context=96, width=8, count=1)
        for device, expected in (("cuda", ["cuda"]), ("cpu", [])):
            seen = []
            with (
                mock.patch.object(graphlab, "cuda_blocking_sync", side_effect=seen.append),
                mock.patch.object(graphlab, "train_trial",
                                  side_effect=lambda *a, **k: seen.append("trial") or 1 / 0),
            ):
                with self.assertRaises(ZeroDivisionError):
                    graphlab.search(spec, self.data, self.root / device, device=device)
            self.assertEqual(seen, expected + ["trial"])


# Runs one GPU entry point in a fresh process, then reads the primary
# context's flags (what every later CUDA wait of that process uses).
PROBE = textwrap.dedent("""
    import ctypes, runpy, sys
    from ugin import modelcore
    modelcore.BLOCKING_SYNC = sys.argv[1] == "on"
    sys.argv = sys.argv[2:]
    runpy.run_module(sys.argv[0], run_name="__main__")
    flags, active = ctypes.c_uint(), ctypes.c_int()
    ctypes.CDLL("libcuda.so.1").cuDevicePrimaryCtxGetState(0, ctypes.byref(flags),
                                                           ctypes.byref(active))
    print("flags", flags.value & 7, "active", active.value, file=sys.stderr)
""")


@unittest.skipUnless(CUDA, "No CUDA device")
class DeviceTests(Fixture):
    def probe(self, switch, *command):
        result = subprocess.run([sys.executable, "-c", PROBE, switch, *command],
                                capture_output=True, text=True, cwd=ROOT, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stderr.strip().splitlines()[-1]

    def test_gpu_workers_run_with_the_flag(self):
        run = self.root / "run"
        train = ["ugin.modeltrain", "train", "--data", str(self.data), "--config",
                 str(self.config), "--output", str(run), "--device", "cuda", "--steps", "2",
                 "--batch", "2", "--eval-every", "2", "--eval-limit", "4"]
        self.assertEqual(self.probe("on", *train), "flags 4 active 1")
        checkpoint = str(run / "step-000000002.pt")
        evaluate = ["ugin.modeltrain", "evaluate", "--checkpoint", checkpoint, "--data",
                    str(self.data), "--output", str(self.root / "eval.json"), "--device",
                    "cuda", "--limit", "4"]
        self.assertEqual(self.probe("on", *evaluate), "flags 0 active 1")
        calibrate = ["ugin.lessonworker", "calibrate", "--checkpoint", checkpoint, "--data",
                     str(self.data), "--output", str(self.root / "calibrated.pt"),
                     "--device", "cuda"]
        self.assertEqual(self.probe("on", *calibrate), "flags 0 active 1")  # switched off
        spec = self.root / "graphs.json"
        spec.write_text(json.dumps(graphlab.propose(context=96, width=8, count=1)))
        search = ["ugin.graphlab", "search", "--spec", str(spec), "--data", str(self.data),
                  "--output", str(self.root / "graphs"), "--steps", "1", "--device", "cuda"]
        self.assertEqual(self.probe("on", *search), "flags 4 active 1")
        # Switched off: CUDA's default (automatic) schedule, as before.
        train[train.index(str(run))] = str(self.root / "run-off")
        self.assertEqual(self.probe("off", *train), "flags 0 active 1")


if __name__ == "__main__":
    unittest.main()

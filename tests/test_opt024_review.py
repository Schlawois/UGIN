"""Speed review 2026-11, group C: R2 (trainer heartbeat and supervisor files
without a per-step fsync), R7 (calibrate with one sync per temperature) and
R8 (NLL-only strategy pilot reviews). The references are the functions as of
ce390ec, copied here; the new code must behave identically."""

import contextlib
import hashlib
import importlib.util
import io
import itertools
import json
import os
import stat
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from ugin import traincontrol, trainservice
from ugin.common import atomic_write, canonical
from ugin.traincontrol import TrainingControl, replace_write

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch
    from test_opt024_core import old_generate
    from test_opt024_train import old_evaluate

    from ugin import lessonworker as lw
    from ugin.modelbundle import export_bundle
    from ugin.modelcore import Model, ModelConfig
    from ugin.modeldata import file_digest, prepare
    from ugin.modeltrain import batch, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
TINY = {"width": 16, "layers": 1, "heads": 2, "context": 128, "expansion": 3,
        "checkpoint_blocks": False}
OUTPUTS = itertools.count()


# --- R2 ---------------------------------------------------------------------


class OldControl(TrainingControl):
    """status() and boundary() of TrainingControl as of ce390ec."""

    def status(self, state, step, checkpoint=None):
        if self.root:
            atomic_write(
                self.root / "trainer.json",
                canonical(
                    {
                        "state": state,
                        "step": step,
                        "checkpoint": checkpoint,
                        "updated": time.time(),
                    }
                ),
            )

    def boundary(self, step, checkpoint):
        desired = self.command()
        hot, _ = self.thermal.update(time.monotonic())
        if desired == "run" and hot:
            desired = self._thermal_wait(step, checkpoint)
            if desired == "stop":
                return True
        if desired != "run":
            saved = str(checkpoint())
            self.status("paused" if desired == "pause" else "stopped", step, saved)
            while desired == "pause":
                time.sleep(0.1)
                desired = self.command()
            if desired == "stop":
                self.status("stopped", step, saved)
                return True
        self.status("running", step)
        return False


class Thermal:
    interval = 0.0

    def __init__(self):
        self.hot_once = False

    def update(self, now):
        hot, self.hot_once = self.hot_once, False
        return hot, None


def drive(cls, root):
    """modeltrain's loop (boundary before each update, a running status with
    the eval checkpoint after it) under scripted owner commands: a pause at
    step 4, heat at step 6, a stop at step 8. Returns what a reader of
    trainer.json sees after every call, the final file and the fsync count."""
    root.mkdir()
    control = root / "control.json"
    thermal = Thermal()
    seen, sleeps = [], []

    def look():
        value = json.loads((root / "trainer.json").read_text())
        seen.append((value["state"], value["step"]))

    def sleep(seconds):
        look()  # what the supervisor sees during a pause
        sleeps.append(seconds)
        if len(sleeps) == 2:  # the owner resumes during the pause
            control.write_text('{"desired": "run"}')

    clock = types.SimpleNamespace(sleep=sleep, monotonic=time.monotonic, time=time.time)
    control.write_text('{"desired": "run"}')
    with (
        mock.patch.object(traincontrol, "time", clock),
        mock.patch.dict(globals(), time=clock),  # OldControl's own references
        mock.patch("os.fsync") as fsync,
    ):
        trainer = cls(root, thermal=thermal)
        for step in range(1, 9):
            if step == 4:
                control.write_text('{"desired": "pause"}')
            if step == 6:
                thermal.hot_once = True
            if step == 8:
                control.write_text('{"desired": "stop"}')
            stop = trainer.boundary(step - 1, lambda step=step: Path(f"step-{step - 1}.pt"))
            look()
            if stop:
                break
            trainer.status("running", step, f"step-{step}.pt" if step % 2 else None)
            look()
    final = json.loads((root / "trainer.json").read_text())
    final.pop("updated")
    return seen, final, fsync.call_count


class ReplaceWriteTests(unittest.TestCase):
    def test_atomic_replace_without_fsync_and_owner_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trainer.json"
            path.write_bytes(b"old")
            before = path.stat().st_ino
            with mock.patch("os.fsync") as fsync:
                replace_write(path, b'{"state":"running"}')
            self.assertEqual(fsync.call_count, 0)
            self.assertEqual(path.read_bytes(), b'{"state":"running"}')
            self.assertNotEqual(path.stat().st_ino, before)  # replaced, never rewritten in place
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["trainer.json"])
            with mock.patch("os.fsync") as fsync:
                atomic_write(path, b"{}")
            self.assertEqual(fsync.call_count, 2)  # the durable path is unchanged


class TrainingControlTests(unittest.TestCase):
    def test_readers_see_the_same_states_and_steps_as_before(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, old_final, old_fsyncs = drive(OldControl, Path(tmp) / "old")
            new, new_final, new_fsyncs = drive(TrainingControl, Path(tmp) / "new")
        self.assertEqual(new, old)
        self.assertEqual(new_final, old_final)
        self.assertEqual(new_final["state"], "stopped")
        self.assertIn(("paused", 3), new)
        self.assertIn(("thermal_pause", 5), new)
        # Durable writes only for paused, thermal_pause and the two stopped
        # writes (file plus folder each); before: all 18 writes, also the
        # 11 running heartbeats and 7 per-step statuses.
        self.assertEqual(new_fsyncs, 2 * 4)
        self.assertEqual(old_fsyncs, 2 * 18)

    def test_boundary_writes_running_only_after_another_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "control.json").write_text('{"desired": "run"}')
            trainer = TrainingControl(root, thermal=Thermal())
            calls = []
            fast = mock.patch.object(traincontrol, "replace_write",
                                     side_effect=lambda p, d: calls.append(json.loads(d)))
            with fast:
                self.assertFalse(trainer.boundary(0, lambda: root / "x.pt"))
                trainer.status("running", 1, "ckpt")
                self.assertFalse(trainer.boundary(1, lambda: root / "x.pt"))
                trainer.status("running", 2)
            self.assertEqual([(c["state"], c["step"], c["checkpoint"]) for c in calls],
                             [("running", 0, None), ("running", 1, "ckpt"), ("running", 2, None)])
            with mock.patch("os.fsync") as fsync:
                trainer.status("completed", 2, "final.pt")
            self.assertEqual(fsync.call_count, 2)
            self.assertEqual(json.loads((root / "trainer.json").read_text())["state"], "completed")

    def test_without_a_control_dir_nothing_is_written(self):
        trainer = TrainingControl(None, thermal=Thermal())
        with mock.patch.object(traincontrol, "replace_write") as fast:
            self.assertFalse(trainer.boundary(0, lambda: None))
            self.assertFalse(trainer.boundary(1, lambda: None))
        fast.assert_not_called()


class HoldsTests(unittest.TestCase):
    def test_only_a_regular_file_with_exactly_these_bytes(self):
        data = canonical({"desired": "run"})
        with tempfile.TemporaryDirectory() as tmp:
            path, other = Path(tmp) / "control.json", Path(tmp) / "other.json"
            self.assertFalse(trainservice.holds(path, data))  # missing
            path.write_bytes(data)
            self.assertTrue(trainservice.holds(path, data))
            for value in (data + b"\n", data[:-1], canonical({"desired": "stop"}), b""):
                path.write_bytes(value)
                self.assertFalse(trainservice.holds(path, data), value)
            path.unlink()
            other.write_bytes(data)
            path.symlink_to(other)  # same bytes behind a planted link
            self.assertFalse(trainservice.holds(path, data))
            path.unlink()
            path.mkdir()
            self.assertFalse(trainservice.holds(path, data))
            path.rmdir()
            os.mkfifo(path)  # no writer: a blocking read would hang the supervisor
            result = []
            reader = threading.Thread(
                target=lambda: result.append(trainservice.holds(path, data)), daemon=True)
            reader.start()
            reader.join(10)
            self.assertFalse(reader.is_alive())
            self.assertEqual(result, [False])


@unittest.skipUnless(sys.platform == "linux", "Linux supervisor")
class SupervisorLoopTests(unittest.TestCase):
    """trainservice.run rewrites control.json only when it differs (also when
    the sandboxed trainer changed it) and samples state.json without fsync."""

    def test_control_json_read_compare_and_state_without_fsync(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "training"
            home.mkdir()
            (home / "attempts").mkdir()
            (home / "config.json").write_text(json.dumps(TINY))
            (home / "data.sqlite").write_bytes(b"rows")
            plan = {"schema": 1, "steps": 10, "batch": 2, "device": "cpu", "eval_every": 5,
                    "config_sha256": trainservice.digest(home / "config.json"),
                    "data_sha256": trainservice.digest(home / "data.sqlite"),
                    "initialize_sha256": None, "lr": 0.0003, "focus_domain": None}
            trainservice.write(home / "plan.json", plan)
            (home / "plan.sha256").write_text(trainservice.digest(home / "plan.json") + "\n")
            trainservice.write(home / "request.json", {"desired": "run"})
            trainservice.write(home / "state.json", {"state": "ready", "step": 0})
            control, target = home / "control.json", Path(tmp) / "elsewhere.json"
            run, pause = canonical({"desired": "run"}), canonical({"desired": "pause"})
            checks = []

            def poll():
                # Before every tick: the file the previous tick left (the old
                # loop rewrote it every tick, so it always held `effective`),
                # then what the trainer or the owner does next.
                tick = len(checks)
                checks.append((control.is_symlink(), control.read_bytes()))
                if tick == 1:
                    control.write_text('{"desired": "stop"}')  # tampered in place
                elif tick == 2:
                    control.unlink()
                    os.mkfifo(control)
                elif tick == 3:
                    control.unlink()
                    target.write_bytes(run)
                    control.symlink_to(target)
                elif tick == 4:
                    trainservice.write(home / "request.json", {"desired": "pause"})
                elif tick == 5:
                    trainservice.write(home / "request.json", {"desired": "stop"})
                    return 0
                return None

            child = mock.Mock(pid=987654, returncode=0)
            child.poll.side_effect = poll
            durable, fast = [], []
            quota = mock.Mock()
            quota.sample.return_value = 0

            def record(log, function):
                def call(path, data):
                    log.append((Path(path).name, data))
                    return function(path, data)

                return call

            with (
                mock.patch("ugin.trainservice.hardware",
                           return_value={"ram_bytes": 8 * 1024**3, "cpu_capacity": 2}),
                mock.patch("ugin.trainservice.process_usage",
                           return_value={"rss_bytes": 32 * 1024**2}),
                mock.patch("ugin.trainservice.subprocess.Popen", return_value=child),
                mock.patch("ugin.trainservice.process_tree_usage",
                           return_value={"rss_bytes": 1024**2, "cpu_seconds": 1,
                                         "pids": [987654]}),
                mock.patch("ugin.trainservice.ScopeMemory"),
                mock.patch("ugin.trainservice.CPUQuota", return_value=quota),
                mock.patch("ugin.trainservice.cpu_temperature", return_value=None),
                mock.patch("ugin.trainservice.time.sleep"),
                mock.patch("ugin.trainservice.os.killpg") as signals,
                mock.patch("ugin.trainservice.atomic_write", record(durable, atomic_write)),
                mock.patch("ugin.trainservice.replace_write", record(fast, replace_write)),
            ):
                result = trainservice.run(home, max_seconds=600)
            self.assertEqual(result["state"], "stopped")
            signals.assert_not_called()
            # What every tick left: `effective`, as a regular file.
            self.assertEqual(checks, [(False, run)] * 5 + [(False, pause)])
            self.assertEqual(target.read_bytes(), run)  # the link target was not written
            # Written before the launch, then only to repair (tamper, FIFO,
            # link) and for the owner's pause; no rewrite on an unchanged tick.
            self.assertEqual([d for n, d in durable if n == "control.json"],
                             [run, run, run, run, pause])
            self.assertEqual([n for n, _ in fast], ["state.json"] * 5)
            self.assertEqual(json.loads(fast[0][1])["state"], "starting")
            self.assertEqual([n for n, _ in durable if n == "state.json"], ["state.json"])


# --- R7 and R8 --------------------------------------------------------------


def old_calibrate(checkpoint, data, output, device="cpu", limit=384):
    """lessonworker.calibrate as of ce390ec."""
    with torch.no_grad():
        model, state = lw.load_checkpoint(checkpoint, device)
        if state["data_sha256"] != lw.file_digest(data):
            raise ValueError("Curriculum candidate/data mismatch")
        model.eval()
        temperature = 1.0
        if hasattr(model, "norm"):  # graph models have no single output scale
            dataset = lw.Dataset(data, "validation", model.config.context)
            try:
                pairs = []
                for index in lw.balanced_indices(dataset, limit):
                    x, y = batch(dataset, [index], model.embedding.weight.device)
                    pairs.append((model(x)[y != -100].float(), y[y != -100]))
            finally:
                dataset.close()

            def loss(value):
                return sum(
                    float(torch.nn.functional.cross_entropy(logits / value, target, reduction="sum"))
                    for logits, target in pairs
                )

            temperature = min(lw.TEMPERATURES, key=lambda value: (loss(value), abs(value - 1)))
            model.norm.weight.div_(temperature)
        save_checkpoint(Path(output), model, None, state["step"], state["data_sha256"],
                        state["settings"], torch.Generator().manual_seed(271))
        return {"temperature": temperature, "checkpoint_sha256": lw.file_digest(output)}


def old_loss(pairs, value):
    """The loss closure of calibrate() as of ce390ec."""
    return sum(
        float(torch.nn.functional.cross_entropy(logits / value, target, reduction="sum"))
        for logits, target in pairs
    )


def old_review(*args, **kwargs):
    """lessonworker.review as of ce390ec, with that day's evaluate and generate."""
    with mock.patch.object(Model, "generate", old_generate):  # also few_shot's
        return _old_review(*args, **kwargs)


def _old_review(checkpoint, data, output, baseline=None, limit=48, device="cpu"):
    checkpoint_sha, data_sha = lw.file_digest(checkpoint), lw.file_digest(data)
    if str(checkpoint).endswith(".npz"):
        if not baseline:
            raise ValueError("A bundle is reviewed against a baseline bundle")
        candidate, _ = lw.load_bundle(checkpoint)
        candidate.to(device)
    else:
        candidate, state = lw.load_checkpoint(checkpoint, device)
        if state["data_sha256"] != lw.file_digest(data):
            raise ValueError("Curriculum candidate/data mismatch")
    if baseline:
        before, _ = lw.load_bundle(baseline, candidate.config.parameters())
        if before.config != candidate.config:
            raise ValueError("Baseline architecture mismatch")
    else:
        torch.manual_seed(state["settings"]["seed"])
        before = lw.build_model(lw.configuration(state["config"]))
    before.to(device)
    dataset = lw.Dataset(data, "validation", candidate.config.context)
    training = lw.Dataset(data, "train", candidate.config.context)
    try:
        indices = lw.balanced_indices(dataset, limit)
        old = old_evaluate(before, dataset, limit=limit, exact=True, indices=indices)
        after = old_evaluate(candidate, dataset, limit=limit, exact=True, indices=indices)
        reachable = lw.reachable_types(dataset.db)
        recall_indices = lw.balanced_indices(training, limit, lw.RECALL_TYPES)
        recall, layers = {}, {}
        for name, model, evaluation in (("baseline", before, old), ("candidate", candidate, after)):
            layers[name] = {"validation": lw._strata(dataset, indices, evaluation, reachable)}
            if recall_indices:
                recall[name] = old_evaluate(
                    model, training, limit=len(recall_indices), exact=True,
                    indices=recall_indices,
                )
                layers[name]["recall"] = lw._strata(training, recall_indices, recall[name])
        planned = lw.domain_indices(dataset, lw.PLANNING)
        planning = {"examples": len(planned)} | {
            name: lw.exact_hits(model, dataset, planned)
            for name, model in (("baseline", before), ("candidate", candidate))} if planned else None
        context_experiment = lw.few_shot(candidate, training, dataset)
    finally:
        dataset.close()
        training.close()
    errors = {"empty": 0, "format_only": 0, "different_answer": 0}
    for failure in after["failures"]:
        generated, reference = failure["generated"], failure["reference"]
        kind = (
            "empty"
            if not generated
            else "format_only"
            if generated.strip() == reference.strip()
            else "different_answer"
        )
        errors[kind] += 1
    result = {
        "scope": "validation_for_learning_strategy_selection_not_final_acceptance",
        "candidate_sha256": checkpoint_sha,
        "data_sha256": data_sha,
        "baseline": old,
        "candidate": after,
        "error_observations": errors,
        "nll_gain": old["nll"] - after["nll"],
        "main_model_activated": False,
        "few_shot_experiment": context_experiment,
        "evaluation_sampling": "Fixed domain/family-type strata chosen without model predictions",
        "strata": layers["candidate"],
        "baseline_strata": layers["baseline"],
        "reachable_share": layers["candidate"]["validation"]["reachable_share"],
        "recall": recall,
    }
    if planning:
        result["planning"] = planning
    if lw.file_digest(checkpoint) != checkpoint_sha or lw.file_digest(data) != data_sha:
        raise ValueError("Learning artifacts changed during review")
    if Path(output).exists():
        raise FileExistsError(output)
    atomic_write(output, canonical(result))
    return result


def trial(report):
    """What metastudy.run takes from a pilot report."""
    candidate, baseline = report["candidate"], report["baseline"]
    safe = all(
        candidate["domains"][domain]["nll"] <= values["nll"] * 1.02
        for domain, values in baseline["domains"].items()
    )
    return {"nll_gain": report["nll_gain"], "exact": candidate["exact"],
            "eligible": safe and report["nll_gain"] > 1e-6}


def free_variable(function, name):
    return function.__closure__[function.__code__.co_freevars.index(name)].cell_contents


def devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@unittest.skipUnless(TORCH, "Torch model")
class LessonWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        rows = [json.loads(line)
                for line in (ROOT / "config/model/demo.jsonl").read_text().splitlines()]
        extra = {"provenance": "test", "license": "test"}
        # Taught facts (recall) and plan steps, so every review section runs.
        rows += [{"domain": "Sprache", "question": f"Merke dir Wort {i}.", "answer": f"w{i}",
                  "family": f"wissen:wort-{i}"} | extra for i in range(24)]
        rows += [{"domain": "Planung", "question": f"Plane Aufgabe {i}.",
                  "answer": f"Mathematik: {i}+1", "family": f"plan-{i}"} | extra
                 for i in range(40)]
        source, cls.data = root / "rows.jsonl", root / "data.sqlite"
        source.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        prepare(source, cls.data, 128)
        cls.checkpoints = {}
        for name, seed in (("a", 5), ("b", 6)):
            torch.manual_seed(seed)
            model = Model(ModelConfig(**TINY)).eval()
            with torch.no_grad():  # as after training: confident, often wrong
                for value in model.parameters():
                    value.add_(torch.randn_like(value) * 0.5)
            model.training_history, model.history_complete = [], True
            path = root / f"{name}.pt"
            save_checkpoint(path, model, None, 3, file_digest(cls.data), {"seed": 5},
                            torch.Generator().manual_seed(1))
            cls.checkpoints[name] = path
            export_bundle(model, root / f"{name}.npz", hashlib.sha256(name.encode()).hexdigest())
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def output(self, name):
        return self.root / f"{name}-{next(OUTPUTS)}"

    def test_calibrate_loss_is_bitwise_the_same_for_all_51_temperatures(self):
        for device, name in ((d, n) for d in devices() for n in ("a", "b")):
            with self.subTest(device=device, model=name):
                compared = []

                def recording_min(values, key):
                    # The new loss and the old one on the very pairs calibrate built.
                    pairs = free_variable(free_variable(key, "loss"), "pairs")
                    self.assertGreater(len(pairs), 10)
                    for value in values:
                        new = key(value)[0]
                        self.assertIsInstance(new, float)
                        compared.append((value, new, old_loss(pairs, value)))
                    return min(values, key=key)

                with mock.patch.object(lw, "min", recording_min, create=True):
                    torch.manual_seed(0)
                    new = lw.calibrate(self.checkpoints[name], self.data, self.output("new"),
                                       device=device)
                self.assertEqual([v for v, _, _ in compared], lw.TEMPERATURES)
                self.assertEqual([n for _, n, _ in compared], [o for _, _, o in compared])
                torch.manual_seed(0)
                old = old_calibrate(self.checkpoints[name], self.data, self.output("old"),
                                    device=device)
                self.assertEqual(new, old)  # temperature and calibrated.pt sha256
                self.assertNotEqual(new["temperature"], 1.0)

    def test_calibrate_without_validation_rows_keeps_temperature_one(self):
        with mock.patch.object(lw, "balanced_indices", return_value=[]):
            torch.manual_seed(0)
            new = lw.calibrate(self.checkpoints["a"], self.data, self.output("new"))
            torch.manual_seed(0)
            old = old_calibrate(self.checkpoints["a"], self.data, self.output("old"))
        self.assertEqual(new, old)
        self.assertEqual(new["temperature"], 1.0)

    def test_full_review_is_unchanged(self):
        baseline = self.root / "b.npz"
        new = lw.review(self.checkpoints["a"], self.data, self.output("new"), baseline=baseline)
        old = old_review(self.checkpoints["a"], self.data, self.output("old"), baseline=baseline)
        self.assertEqual(new, old)
        self.assertEqual(canonical(new), canonical(old))
        self.assertTrue(new["recall"] and new["planning"] and new["candidate"]["failures"])

    def test_nll_only_pilot_review_gives_the_same_strategy_evidence(self):
        for checkpoint, baseline in ((self.checkpoints["a"], self.root / "b.npz"),
                                     (self.checkpoints["b"], self.root / "a.npz"),
                                     (self.checkpoints["a"], self.root / "a.npz")):
            with self.subTest(checkpoint=checkpoint.name, baseline=baseline.name):
                path = self.output("pilot")
                pilot = lw.review(checkpoint, self.data, path, baseline=baseline, nll_only=True)
                full = old_review(checkpoint, self.data, self.output("old"), baseline=baseline)
                self.assertEqual(json.loads(path.read_text()), pilot)
                self.assertEqual(trial(pilot), trial(full))
                for side in ("baseline", "candidate"):
                    expected = {k: v for k, v in full[side].items() if k != "failures"}
                    self.assertEqual({k: v for k, v in pilot[side].items() if k != "failures"},
                                     expected)
                    self.assertEqual(pilot[side]["failures"], [])
                self.assertEqual(pilot["nll_gain"], full["nll_gain"])
                self.assertEqual(pilot["mode"], "nll_only")
                self.assertFalse(pilot["main_model_activated"])
                self.assertEqual(pilot["candidate"]["split"], "validation")
                for skipped in ("recall", "planning", "few_shot_experiment", "strata"):
                    self.assertNotIn(skipped, pilot)
        with self.assertRaises(FileExistsError):
            lw.review(self.checkpoints["a"], self.data, path, baseline=self.root / "b.npz",
                      nll_only=True)

    def test_nll_only_pilot_skips_recall_planning_and_few_shot(self):
        def refuse(*args, **kwargs):
            raise AssertionError("not part of a pilot review")

        with (
            mock.patch.object(lw, "exact_hits", refuse),
            mock.patch.object(lw, "few_shot", refuse),
            mock.patch.object(lw, "_strata", refuse),
            mock.patch.object(Model, "generate", refuse),  # no failure texts
        ):
            lw.review(self.checkpoints["a"], self.data, self.output("pilot"),
                      baseline=self.root / "b.npz", nll_only=True)

    def test_command_line_flag_reaches_review(self):
        argv = ["lessonworker", "review", "--checkpoint", "c.pt", "--data", "d.sqlite",
                "--output", "r.json", "--baseline", "i.npz", "--device", "cpu"]
        for extra, expected in (([], False), (["--nll-only"], True)):
            with (
                mock.patch.object(sys, "argv", argv + extra),
                mock.patch.object(lw, "review", return_value={}) as review,
                mock.patch.object(lw.torch, "set_num_threads"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                lw.main()
            self.assertEqual(review.call_args.kwargs["nll_only"], expected)


class MetastudyTests(unittest.TestCase):
    def test_pilot_reviews_ask_for_the_nll_only_mode(self):
        from ugin import metastudy

        report = {"baseline": {"nll": 2.0, "domains": {"Logik": {"nll": 2.0}}},
                  "candidate": {"nll": 1.5, "exact": 3, "domains": {"Logik": {"nll": 1.5}}},
                  "nll_gain": 0.5}
        calls = []

        def task(operation, args, log, **kwargs):
            calls.append((operation, [str(a) for a in args]))
            output = Path(args[args.index("--output") + 1])
            output.write_text(json.dumps(report) if operation == "lesson-review" else "x")

        with tempfile.TemporaryDirectory() as tmp:
            config, data = Path(tmp) / "config.json", Path(tmp) / "data.sqlite"
            config.write_text(json.dumps(TINY))
            data.write_bytes(b"rows")
            home = Path(tmp) / "experiment"
            metastudy.initialize(home, config, data, rates=(0.001, 0.0001), steps=1)
            metastudy.command(home, "run")
            with (
                mock.patch("ugin.learningplan.bounded_task", task),
                mock.patch.object(metastudy, "initialize_directory",
                                  side_effect=lambda factory, folder, *a, **k: folder.mkdir()),
                mock.patch.object(metastudy, "train_command"),
                mock.patch.object(metastudy, "run_training", return_value={"state": "completed"}),
                mock.patch.object(metastudy, "latest",
                                  side_effect=lambda folder: (1, folder / "step-000000001.pt")),
            ):
                state = metastudy.run(home, max_seconds=60)
        reviews = [args for operation, args in calls if operation == "lesson-review"]
        self.assertEqual(len(reviews), 2)
        self.assertTrue(all(args[-1] == "--nll-only" for args in reviews))
        self.assertEqual(state["phase"], "completed")
        self.assertEqual([(t["nll_gain"], t["exact"], t["eligible"]) for t in state["trials"]],
                         [(0.5, 3, True)] * 2)


if __name__ == "__main__":
    unittest.main()

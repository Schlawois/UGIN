"""Pass 2 trainer items: the same bytes as the code before them, which is
copied here as the reference where it changed.

P2-A3: the train rows staged on the device once per run.
P2-A2: the evaluation checkpoint written while the evaluations run.
P2-A4: the trainer's validation without generating the missed answers."""

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import random
import tempfile
import threading
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch
    from test_opt024_train import GRAPH_SPEC

    from ugin import modeltrain, trainservice
    from ugin.modelcore import Model, ModelConfig
    from ugin.modeldata import Dataset, prepare, split_for
    from ugin.modeltrain import (
        StagedRows,
        accumulate_gradients,
        area_weights,
        batch,
        count_tokens,
        draw_indices,
        length_chunks,
        save_checkpoint,
        step_tokens,
        train,
    )

CONTEXT = 96


# The pre-change functions (181d1c9), kept verbatim as references.
def old_step_tokens(dataset, indices, batch):
    rows = [dataset[i] for i in indices]
    targets = sum(sum(t != -100 for t in labels) for _, labels, _ in rows)
    positions = sum(
        len(rows[o : o + batch]) * max(len(r[0]) for r in rows[o : o + batch])
        for o in range(0, len(rows), batch)
    )
    return positions, targets


def old_length_chunks(dataset, indices, rows):
    length = {i: len(dataset[i][0]) for i in indices}
    chunks = []
    for index in sorted(indices, key=length.__getitem__):
        if (
            not chunks
            or len(chunks[-1]) == rows
            or (len(chunks[-1]) + 1) * length[index] > modeltrain.POSITION_BUDGET
        ):
            chunks.append([])
        chunks[-1].append(index)
    return chunks


def old_save_checkpoint(path, model, optimizer, step, data_sha, settings, generator):
    """Writes the immutable checkpoint and returns its sha256 (no re-read)."""
    state = {
        "schema": 1,
        "training_history": getattr(model, "training_history", []),
        "history_complete": getattr(model, "history_complete", False),
        "config": asdict(model.config),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer else None,
        "step": step,
        "data_sha256": data_sha,
        "settings": settings,
        "sampler_rng": generator.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all()
        if model.embedding.weight.device.type == "cuda"
        else [],
        "torch_version": str(torch.__version__),
    }
    if getattr(model, "training_lineage", None) is not None:
        from ugin.lineage import model_payload

        state["schema"] = 2
        state["training_lineage"] = model_payload(model)
        del state[
            "training_history"
        ]  # Exact source hashes live in the bounded binary payload.
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            writer = modeltrain._Hashing(stream)
            torch.save(state, writer)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(name, path)  # immutable checkpoint; never overwrite a previous one
    finally:
        Path(name).unlink(missing_ok=True)
    return writer.sha.hexdigest()


@contextlib.contextmanager
def old_writer(directory, arguments, device):
    """The order before P2-A2 in place of the thread: nothing while the
    evaluations run, then at the join old_save_checkpoint of that moment
    (after them and the dataset check)."""
    path = Path(directory) / "reference.tmp"
    try:
        yield lambda: (str(path), old_save_checkpoint(path, *arguments))
    finally:
        path.unlink(missing_ok=True)


def train_family(stem):
    """A family name of ``stem`` that the hash split puts into train."""
    return next(f"{stem}-{k}" for k in range(1000) if split_for(f"{stem}-{k}") == "train")


def write_data(root):
    rows = [
        dict(domain="Mathematik" if n % 2 else "Sprache",
             question=f"{n}*7?" + " bitte" * (n % 5), answer=str(n * 7), family=f"opt-{n}")
        for n in range(80)
    ]
    # Taught facts (the recall rows) and plain text up to the full context.
    rows += [dict(domain="Sprache", question=f"Was ist Fakt {n}?", answer=f"Fakt{n}",
                  family=f"wissen:fakt-{n}") for n in range(12)]
    rows += [dict(domain="Sprache", question="", answer=text, family=train_family(f"text{n}"))
             for n, text in enumerate(("a", "lang " * 9, "x" * (CONTEXT - 1)))]
    source = root / "data.jsonl"
    source.write_text("".join(
        json.dumps(row | {"provenance": "synthetic test", "license": "local test"}) + "\n"
        for row in rows))
    data = root / "data.sqlite"
    prepare(source, data, CONTEXT)
    return data


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class Fixture(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = ModelConfig(width=32, layers=1, heads=2, context=CONTEXT,
                                  checkpoint_blocks=False)
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps(asdict(self.config)))
        self.graph_path = self.root / "graph.json"
        self.graph_path.write_text(json.dumps({"kind": "graph", "context": CONTEXT,
                                               "spec": GRAPH_SPEC}))
        self.data = write_data(self.root)
        self.training = Dataset(self.data, "train", CONTEXT)
        self.weight_of = area_weights(self.training)

    def tearDown(self):
        self.training.close()
        self.temp.cleanup()

    def args(self, name, steps, **changes):
        values = dict(
            data=str(self.data), config=str(self.config_path), output=str(self.root / name),
            device="cpu", precision="float32", steps=steps, batch=4, accumulate=2, lr=0.001,
            warmup=2, seed=13, eval_every=2, eval_limit=8, resume=None, initialize=None,
            microbatch=None, checkpoint_seconds=0, eval_exact=True, train_eval=True,
        )
        return argparse.Namespace(**(values | changes))


@unittest.skipUnless(TORCH, "Optional model training dependency is not installed")
class StagedRowsTests(Fixture):
    def test_staged_batches_equal_batch_and_weights(self):
        lengths = [len(self.training[i][0]) for i in range(len(self.training))]
        self.assertEqual(max(lengths), CONTEXT)  # a row fills the whole context
        rng = random.Random(3)
        everything = list(range(len(self.training)))
        chunks = [[i] for i in everything] + [everything]
        chunks += [rng.choices(everything, k=rng.randint(1, 9)) for _ in range(200)]
        for name in devices():
            device = torch.device(name)
            staged = StagedRows(self.training, self.weight_of, device)
            for chunk in chunks:
                x, y = batch(self.training, chunk, device)
                weights = torch.tensor([self.weight_of[i] for i in chunk], device=device)
                for new, old in zip(staged.batch(chunk), (x, y, weights)):
                    self.assertEqual((new.dtype, new.shape, new.device),
                                     (old.dtype, old.shape, old.device))
                    self.assertTrue(new.is_contiguous())
                    self.assertTrue(torch.equal(new, old))

    def test_token_counts_and_chunks_stay_the_same(self):
        staged = StagedRows(self.training, self.weight_of, torch.device("cpu"))
        generator = torch.Generator().manual_seed(11)
        for draw in range(60):
            size, accumulate = (4, 2) if draw % 2 else (16, 1)
            indices = draw_indices(generator, len(self.training), size, accumulate)
            expected = old_step_tokens(self.training, indices, size)
            self.assertEqual(step_tokens(self.training, indices, size), expected)
            self.assertEqual(step_tokens(self.training, indices, size, staged), expected)
            for budget in (768, 150, 10):
                for rows in (1, 3, size * accumulate):
                    with mock.patch.object(modeltrain, "POSITION_BUDGET", budget):
                        expected = old_length_chunks(self.training, indices, rows)
                        self.assertEqual(length_chunks(self.training, indices, rows), expected)
                        self.assertEqual(
                            length_chunks(self.training, indices, rows, staged), expected)

    def test_five_updates_give_bitwise_equal_gradients(self):
        for name in devices():
            device = torch.device(name)
            torch.manual_seed(7)
            reference = Model(self.config).to(device)
            candidate = Model(self.config).to(device)
            candidate.load_state_dict(reference.state_dict())
            optimizers = [torch.optim.AdamW(m.parameters(), lr=0.01)
                          for m in (reference, candidate)]
            staged = StagedRows(self.training, self.weight_of, device)
            generator = torch.Generator().manual_seed(5)
            for update in range(5):
                indices = draw_indices(generator, len(self.training), 8, 2)
                losses = []
                for model, optimizer, rows in zip((reference, candidate), optimizers,
                                                  (None, staged)):
                    optimizer.zero_grad(set_to_none=True)
                    losses.append(accumulate_gradients(model, self.training, indices, 8,
                                                       self.weight_of, device, staged=rows))
                self.assertEqual(losses[1], losses[0])
                for a, b in zip(reference.parameters(), candidate.parameters()):
                    self.assertTrue(torch.equal(b.grad, a.grad), (name, update))
                for optimizer in optimizers:
                    optimizer.step()

    def run_training(self, name, steps, epochs, **changes):
        with (
            mock.patch.object(modeltrain, "STAGE_EPOCHS", epochs),
            mock.patch.object(modeltrain, "StagedRows", wraps=StagedRows) as staging,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            train(self.args(name, steps, **changes))
        folder = self.root / name
        files = {p.name: sha(p) for p in sorted(folder.glob("step-*.pt"))}
        return staging.call_count, (folder / "metrics.jsonl").read_bytes(), files

    def test_staged_run_writes_the_same_metrics_and_checkpoints(self):
        for changes in ({}, {"microbatch": 3}, {"focus_domain": "Mathematik"},
                        {"sampler": "epoch", "schedule": "cosine"}):
            label = "-".join(f"{k}{v}" for k, v in changes.items())
            plain = self.run_training("plain" + label, 6, 10**9, **changes)
            staged = self.run_training("staged" + label, 6, 0, **changes)
            self.assertEqual((plain[0], staged[0]), (0, 1))
            self.assertEqual(staged[1], plain[1], changes)  # metrics.jsonl byte for byte
            self.assertEqual(staged[2], plain[2], changes)  # every checkpoint's sha256
            self.assertEqual(sorted(plain[2]), [f"step-{k:09d}.pt" for k in (2, 4, 6)])
        records = [json.loads(line) for line in staged[1].splitlines()]
        self.assertIn("recall", records[-1])
        self.assertIn("train", records[-1])

    def test_resumed_staged_run_continues_exactly(self):
        whole = self.run_training("whole", 6, 0)
        self.run_training("first", 4, 0)
        resume = dict(resume=str(self.root / "first/step-000000004.pt"), config=None)
        plain = self.run_training("plain", 6, 10**9, **resume)
        staged = self.run_training("staged", 6, 0, **resume)
        self.assertEqual(staged[1:], plain[1:])
        # The same updates as the run that never stopped (only the
        # checkpoint's lineage records the resume).
        strip = [{k: v for k, v in json.loads(line).items() if k != "sha256"}
                 for line in staged[1].splitlines()]
        self.assertEqual(strip, [{k: v for k, v in json.loads(line).items() if k != "sha256"}
                                 for line in whole[1].splitlines()[4:]])

    def test_only_runs_of_an_epoch_or_more_stage(self):
        per_step = 4 * 2
        short = (len(self.training) - 1) // per_step
        self.assertEqual(self.run_training("short", short, 1)[0], 0)
        self.assertEqual(self.run_training("long", short + 1, 1)[0], 1)
        # The sampler replay (selfimprove's token check) still adds up.
        records = [json.loads(line) for line in
                   (self.root / "long/metrics.jsonl").read_text().splitlines()]
        replay = count_tokens(self.data, CONTEXT, short + 1, 4, 2, 13)
        self.assertEqual(sum(r["tokens"] for r in records), replay["tokens"])
        self.assertEqual(sum(r["target_tokens"] for r in records), replay["target_tokens"])


@unittest.skipUnless(TORCH, "Optional model training dependency is not installed")
class CheckpointWhileEvaluatingTests(Fixture):
    """Every run twice: as built, and with old_writer and old_save_checkpoint
    in place of the thread (evaluate, check the data, then save)."""

    def run_twice(self, name, faults=(), triggers=None, **changes):
        return [self.run_once(f"{name}-{kind}", kind == "old", faults, triggers, **changes)
                for kind in ("new", "old")]

    def run_once(self, name, old, faults, triggers, **changes):
        folder, control = self.root / name, self.root / (name + "-control")
        control.mkdir()
        (control / "control.json").write_text('{"desired": "run"}')
        triggers = dict(triggers or {})
        statuses, threads, evaluations, fsyncs, changed = [], [], [], [], []
        real = dict(status=modeltrain.TrainingControl.status, evaluate=modeltrain.evaluate,
                    digest=modeltrain.file_digest, write=modeltrain.write_checkpoint,
                    fsync=os.fsync)

        def status(trainer, state, step, checkpoint=None):
            statuses.append((state, step, checkpoint and Path(checkpoint).name))
            desired = triggers.pop((state, step), None)  # the owner, once
            if desired:
                (control / "control.json").write_text(json.dumps({"desired": desired}))
            return real["status"](trainer, state, step, checkpoint)

        def evaluate(*args, **kwargs):
            # Calls 2 and 3: the validation and recall evaluations of step 4.
            if "data" in faults and len(evaluations) == 2:
                changed.append(True)
            if "evaluate" in faults and len(evaluations) == 3:
                raise RuntimeError("evaluation failed")
            before = torch.get_rng_state()
            result = real["evaluate"](*args, **kwargs)
            evaluations.append(torch.equal(torch.get_rng_state(), before))
            return result

        def fsync(fd):
            fsyncs.append(fd)
            if "fsync" in faults and len(fsyncs) == 2:  # the checkpoint of step 4
                raise OSError(5, "fsync failed")
            return real["fsync"](fd)

        def write(*args, **kwargs):
            threads.append(threading.current_thread() is threading.main_thread())
            return real["write"](*args, **kwargs)

        patches = [
            mock.patch.object(modeltrain.TrainingControl, "status", status),
            mock.patch.object(modeltrain, "evaluate", evaluate),
            mock.patch.object(modeltrain, "file_digest",
                              lambda path: "changed" if changed else real["digest"](path)),
            mock.patch.object(modeltrain, "write_checkpoint", write),
            mock.patch.object(os, "fsync", fsync),
        ]
        if old:
            patches += [
                mock.patch.object(modeltrain, "checkpoint_state", lambda *arguments: arguments),
                mock.patch.object(modeltrain, "checkpoint_writer", old_writer),
                mock.patch.object(modeltrain, "save_checkpoint", old_save_checkpoint),
            ]
        error = None
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            try:
                train(self.args(name, 6, control_dir=str(control), **changes))
            except Exception as exc:
                error = (type(exc), str(exc))
        self.assertTrue(all(evaluations), name)  # no evaluation drew a random number
        outcome = dict(
            error=error,
            metrics=(folder / "metrics.jsonl").read_bytes(),
            checkpoints={p.name: sha(p) for p in folder.glob("*.pt")},
            others=sorted(p.name for p in folder.iterdir() if p.suffix != ".pt"),
            statuses=statuses,
        )
        return outcome, threads

    def test_the_same_metrics_checkpoints_and_statuses(self):
        cases = [("model", {}), ("graph", {"config": str(self.graph_path)})]
        if torch.cuda.is_available():
            cases.append(("cuda", {"device": "cuda"}))
        for label, changes in cases:
            (new, threads), (old, unused) = self.run_twice(label, **changes)
            self.assertEqual(unused, [])  # the reference saved only the old way
            self.assertEqual(new, old, label)
            self.assertIsNone(new["error"])
            self.assertEqual(sorted(new["checkpoints"]),
                             [f"step-{k:09d}.pt" for k in (2, 4, 6)])
            self.assertEqual(new["others"], ["metrics.jsonl", "run.json"])  # no .tmp left
            self.assertEqual(new["statuses"][-1], ("completed", 6, "step-000000006.pt"))
            self.assertEqual(threads, [False] * 3)  # each written beside its evaluations
        records = [json.loads(line) for line in new["metrics"].splitlines()]
        self.assertEqual([("recall" in r, "train" in r) for r in records[1::2]],
                         [(True, False), (True, False), (True, True)])

    def test_faults_end_as_before(self):
        errors = {
            "fsync": (OSError, "[Errno 5] fsync failed"),
            "data": (ValueError, "Dataset changed during run; refusing checkpoint"),
            "evaluate": (RuntimeError, "evaluation failed"),
        }
        for fault, error in errors.items():
            (new, _), (old, _) = self.run_twice(fault, faults=(fault,))
            self.assertEqual(new, old, fault)
            self.assertEqual(new["error"], error)
            # Nothing linked for step 4, no temporary file, no line for it.
            self.assertEqual(sorted(new["checkpoints"]), ["step-000000002.pt"])
            self.assertEqual(new["others"], ["metrics.jsonl", "run.json"])
            self.assertEqual(len(new["metrics"].splitlines()), 3)

    def test_pause_and_stop_at_the_next_boundary(self):
        cases = {
            # After an evaluation step the boundary reuses its checkpoint.
            "stop-after-eval": ({("running", 4): "stop"}, (2, 4), [False, False]),
            # Otherwise it saves one (synchronously, as before).
            "stop-plain": ({("running", 3): "stop"}, (2, 3), [False, True]),
            "pause": ({("running", 4): "pause", ("paused", 4): "run"}, (2, 4, 6), [False] * 3),
        }
        for label, (triggers, steps, writers) in cases.items():
            (new, threads), (old, _) = self.run_twice(label, triggers=triggers)
            self.assertEqual(new, old, label)
            self.assertEqual(sorted(new["checkpoints"]), [f"step-{k:09d}.pt" for k in steps])
            self.assertEqual(threads, writers, label)
            self.assertEqual(new["others"], ["metrics.jsonl", "run.json"])
        self.assertIn(("paused", 4, "step-000000004.pt"), new["statuses"])
        self.assertEqual(new["statuses"][-1], ("completed", 6, "step-000000006.pt"))

    def test_save_checkpoint_keeps_its_bytes_and_cleans_up(self):
        torch.manual_seed(3)
        model = Model(self.config)
        optimizer = torch.optim.AdamW(model.parameters())
        model(torch.zeros(1, 4, dtype=torch.long)).sum().backward()
        optimizer.step()
        arguments = (5, "0" * 64, {"seed": 1}, torch.Generator().manual_seed(9))
        for label, state in (("with", optimizer), ("without", None)):
            old, new = self.root / f"old-{label}.pt", self.root / f"new-{label}.pt"
            digest = old_save_checkpoint(old, model, state, *arguments)
            self.assertEqual(save_checkpoint(new, model, state, *arguments), digest)
            self.assertEqual(new.read_bytes(), old.read_bytes())
            self.assertEqual(sha(new), digest)
        with self.assertRaises(FileExistsError):  # never overwrites
            save_checkpoint(new, model, None, *arguments)
        with mock.patch.object(os, "fsync", side_effect=OSError(28, "full")):
            with self.assertRaises(OSError):
                save_checkpoint(self.root / "full.pt", model, optimizer, *arguments)
        self.assertFalse((self.root / "full.pt").exists())
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_ctrl_c_while_joining_the_writer_still_cleans_up(self):
        model = Model(self.config)
        state = modeltrain.checkpoint_state(model, None, 1, "0" * 64, {"seed": 1},
                                            torch.Generator().manual_seed(9))
        shutdown = modeltrain.ThreadPoolExecutor.shutdown
        calls = []

        def interrupted_once(pool, *args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise KeyboardInterrupt
            return shutdown(pool, *args, **kwargs)

        with mock.patch.object(modeltrain.ThreadPoolExecutor, "shutdown", interrupted_once):
            with self.assertRaises(KeyboardInterrupt):
                with modeltrain.checkpoint_writer(self.root, state, torch.device("cpu")) as join:
                    join()
        self.assertEqual(len(calls), 2)
        self.assertEqual(list(self.root.glob("*.tmp")), [])


@unittest.skipUnless(TORCH, "Optional model training dependency is not installed")
class ValidationWithoutMissesTests(Fixture):
    def run_training(self, home, misses, **changes):
        real = modeltrain.evaluate

        def evaluate(model, dataset, *args, **kwargs):
            if misses and dataset.split == "validation":
                kwargs["misses"] = True  # the call before P2-A4
            return real(model, dataset, *args, **kwargs)

        with (
            mock.patch.object(modeltrain, "evaluate", evaluate),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            train(self.args(f"{home}/attempts/a", 6, **changes))
        folder = self.root / home / "attempts/a"
        records = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        files = {p.name: sha(p) for p in folder.glob("step-*.pt")}
        chosen, _ = trainservice.best(self.root / home)
        return records, files, chosen.name

    def test_the_same_metrics_without_failure_texts(self):
        for label, changes in (("model", {}), ("graph", {"config": str(self.graph_path)})):
            old, old_files, old_best = self.run_training(label + "-old", True, **changes)
            new, new_files, new_best = self.run_training(label + "-new", False, **changes)
            evaluated = [r["validation"] for r in old if "validation" in r]
            self.assertTrue(any(v["failures"] for v in evaluated), label)  # misses were there
            for record in old:
                if "validation" in record:
                    record["validation"]["failures"] = []
            # metrics.jsonl byte for byte once the old failure texts are removed
            self.assertEqual([json.dumps(r) for r in new], [json.dumps(r) for r in old], label)
            self.assertEqual(new_files, old_files, label)
            self.assertEqual(new_best, old_best, label)  # the same selected checkpoint


if __name__ == "__main__":
    unittest.main()

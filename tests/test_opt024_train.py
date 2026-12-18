import argparse
import importlib.util
import json
import math
import tempfile
import time
import types
import unittest
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest import mock

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch
    from test_opt024_core import old_generate  # Model.generate as of ce390ec
    from torch.nn import functional as F

    from ugin import modeltrain
    from ugin.memorymanager import TrainingSession
    from ugin.modelcore import Model, ModelConfig
    from ugin.modeldata import Dataset, file_digest, prepare
    from ugin.modeltrain import (
        accumulate_gradients,
        area_weights,
        batch,
        count_tokens,
        evaluate,
        length_chunks,
        load_checkpoint,
        save_checkpoint,
        train,
    )
    from ugin.modeltypes import build_model, configuration

GRAPH_SPEC = {
    "schema": 1,
    "context": 96,
    "embedding": 16,
    "nodes": [
        {"id": "conv", "op": "causal_conv", "inputs": ["input"], "width": 16,
         "kernel": 3, "dilation": 1},
        {"id": "att", "op": "attention", "inputs": ["conv"], "heads": 2},
        {"id": "mem", "op": "gru", "inputs": ["att"], "width": 16},
        {"id": "norm", "op": "rmsnorm", "inputs": ["mem"]},
    ],
    "output": "norm",
}


# The pre-change functions (ce390ec), kept verbatim as references.
def old_loss_sum(model, x, y):
    logits = model(x)
    selected = y != -100
    return F.cross_entropy(logits[selected].float(), y[selected], reduction="sum"), int(
        selected.sum()
    )


def old_evaluate(model, dataset, limit=128, exact=False, indices=None):
    with torch.no_grad():
        if type(limit) is not int or limit <= 0:
            raise ValueError("Evaluation limit must be positive")
        model.eval()
        device = model.embedding.weight.device
        totals, failures = [0.0, 0, 0, 0], []
        domains: dict[str, list[float]] = {}
        # Fixed evenly distributed subset, no sampling of promising examples.
        if indices is None:
            count = min(limit, len(dataset))
            indices = [i * len(dataset) // count for i in range(count)]
        elif (
            not isinstance(indices, list)
            or not 1 <= len(indices) <= limit
            or len(set(indices)) != len(indices)
            or any(type(i) is not int or not 0 <= i < len(dataset) for i in indices)
        ):
            raise ValueError("Invalid fixed evaluation indices")
        for index in indices:
            x, y = batch(dataset, [index], device)
            value, tokens = old_loss_sum(model, x, y)
            if not math.isfinite(float(value)):
                raise ValueError("Nonfinite evaluation loss")
            row = dataset[index][2]
            hit = 0
            if exact:
                generate = (old_generate.__get__(model) if isinstance(model, Model)
                            else model.generate)  # the reference: ce390ec's loop
                generated = generate(row["prefix"], len(row["answer"].encode()) + 1)
                hit = int(generated == list(row["answer"].encode()) + [257])
                if not hit:
                    failures.append(
                        {
                            "index": index,
                            "family": row["family"],
                            "domain": row["domain"],
                            "question": row["question"],
                            "reference": row["answer"],
                            "generated": bytes(t for t in generated if t < 256).decode(
                                "utf-8", errors="replace"
                            ),
                        }
                    )
            for target in (totals, domains.setdefault(row["domain"], [0.0, 0, 0, 0])):
                target[0] += float(value)
                target[1] += tokens
                target[2] += hit
                target[3] += 1

        def report(values):
            return {
                "nll": values[0] / values[1],
                "answer_bytes_with_eos": values[1],
                "exact": values[2] if exact else None,
                "examples": values[3],
            }

        return report(totals) | {
            "split": dataset.split,
            "total_examples": len(dataset),
            "domains": {k: report(v) for k, v in domains.items()},
            "failures": failures,
        }


def old_area_loss(model, x, y, weights):
    logits = model(x)
    selected = y != -100
    losses = F.cross_entropy(logits[selected].float(), y[selected], reduction="none")
    return (losses * weights[selected.nonzero()[:, 0]]).sum(), losses.sum()


def old_update(model, dataset, indices, microbatch, weight_of, device):
    train_loss = 0.0
    for offset in range(0, len(indices), microbatch):
        chunk = indices[offset : offset + microbatch]
        x, y = batch(dataset, chunk, device)
        weights = torch.tensor([weight_of[i] for i in chunk], device=device)
        value, tokens_loss = old_area_loss(model, x, y, weights)
        if not torch.isfinite(value):
            raise ValueError("Nonfinite loss; update aborted")
        (value / len(indices)).backward()
        train_loss += float(tokens_loss.detach())
    return train_loss


class FakeClock:
    """time.monotonic for modeltrain only: one second per call, plus jumps."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        self.now += 1.0
        return self.now


@unittest.skipUnless(TORCH, "Optional model training dependency is not installed")
class OptimizedTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = ModelConfig(width=32, layers=1, heads=2, context=96,
                                  checkpoint_blocks=False)
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps(asdict(self.config)))
        rows = [
            dict(domain="Mathematik" if n % 2 else "Sprache",
                 question=f"{n}*7?" + " bitte" * (n % 5), answer=str(n * 7),
                 family=f"opt-{n}", provenance="synthetic test", license="local test")
            for n in range(80)
        ]
        source = self.root / "data.jsonl"
        source.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.data = self.root / "data.sqlite"
        prepare(source, self.data, 96)
        self.train_split = Dataset(self.data, "train", 96)
        self.validation = Dataset(self.data, "validation", 96)

    def tearDown(self):
        self.train_split.close()
        self.validation.close()
        self.temp.cleanup()

    def fit(self, model, steps=300):
        """Partly learned: a mix of hits and misses at several answer positions."""
        indices = list(range(len(self.train_split)))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        for step in range(steps):
            optimizer.zero_grad()
            start = step * 8 % len(indices)  # small batches fit the graph's limits
            x, y = batch(self.train_split, (indices * 2)[start : start + 8], torch.device("cpu"))
            value, count = old_loss_sum(model, x, y)
            (value / count).backward()
            optimizer.step()
        return model

    def first_wrong(self, model, dataset, indices):
        result = []
        with torch.no_grad():
            for index in indices:
                x, y = batch(dataset, [index], torch.device("cpu"))
                scores = model(x)[y != -100].float()
                scores[:, [256, 258]] = -torch.inf
                wrong = (scores.argmax(-1) != y[y != -100]).tolist()
                result.append(wrong.index(True) if any(wrong) else -1)
        return result

    def assert_exact_evaluation_identical(self, model):
        indices = list(range(len(self.train_split)))
        positions = self.first_wrong(model, self.train_split, indices)
        # The comparison covers hits, misses at the first byte and later misses.
        self.assertIn(-1, positions)
        self.assertIn(0, positions)
        self.assertTrue(any(k > 0 for k in positions))
        for dataset, chosen, limit in ((self.train_split, indices, len(indices)),
                                       (self.validation, None, 128)):
            old = old_evaluate(model, dataset, limit, exact=True, indices=chosen)
            new = evaluate(model, dataset, limit, exact=True, indices=chosen)
            self.assertEqual(new, old)  # exact, failures, nll, bytes and domains
            counted = evaluate(model, dataset, limit, exact=True, indices=chosen, misses=False)
            self.assertEqual(counted, old | {"failures": []})
            self.assertEqual(evaluate(model, dataset, limit, indices=chosen),
                             old_evaluate(model, dataset, limit, indices=chosen))

    def test_teacher_forced_exact_matches_generation_transformer(self):
        torch.manual_seed(5)
        self.assert_exact_evaluation_identical(self.fit(Model(self.config)))

    def test_teacher_forced_exact_matches_generation_graph(self):
        torch.manual_seed(5)
        model = build_model(configuration({"kind": "graph", "context": 96, "spec": GRAPH_SPEC}))
        self.assert_exact_evaluation_identical(self.fit(model))

    def test_batched_train_eval_close_to_per_row(self):
        model = self.fit(Model(self.config), steps=30)
        indices = list(range(len(self.train_split)))
        self.assertGreater(len(indices), 32)  # several padded chunks
        old = old_evaluate(model, self.train_split, len(indices), indices=indices)
        new = evaluate(model, self.train_split, len(indices), indices=indices, batched=True)
        self.assertLess(abs(new["nll"] - old["nll"]), 1e-5 * old["nll"])
        for name in ("answer_bytes_with_eos", "exact", "examples", "split", "total_examples",
                     "failures"):
            self.assertEqual(new[name], old[name])
        self.assertEqual(list(new["domains"]), list(old["domains"]))
        for domain, values in old["domains"].items():
            self.assertLess(abs(new["domains"][domain]["nll"] - values["nll"]),
                            1e-5 * values["nll"])
            self.assertEqual({k: v for k, v in new["domains"][domain].items() if k != "nll"},
                             {k: v for k, v in values.items() if k != "nll"})
        with self.assertRaises(ValueError):
            evaluate(model, self.train_split, 4, exact=True, batched=True)

    def test_sorted_budget_chunks_keep_the_update(self):
        weight_of = area_weights(self.train_split)
        indices = [3, 17, 0, 9, 3, 25, 11, 30]  # with a repeated row, as the sampler draws
        reference, candidate = Model(self.config), Model(self.config)
        candidate.load_state_dict(reference.state_dict())
        cpu = torch.device("cpu")
        old_loss = old_update(reference, self.train_split, indices, 8, weight_of, cpu)
        with mock.patch.object(modeltrain, "POSITION_BUDGET", 150):
            chunks = length_chunks(self.train_split, indices, 8)
            new_loss = accumulate_gradients(candidate, self.train_split, indices, 8,
                                            weight_of, cpu)
        self.assertGreater(len(chunks), 1)  # really split and reordered
        self.assertAlmostEqual(new_loss, old_loss, delta=1e-5 * old_loss)
        for a, b in zip(reference.parameters(), candidate.parameters()):
            torch.testing.assert_close(b.grad, a.grad, rtol=1e-5, atol=1e-8)

    def test_chunks_cap_rows_and_positions(self):
        indices = [5, 1, 5, 20, 33, 2, 8, 13, 21, 34, 0, 7]
        length = {i: len(self.train_split[i][0]) for i in indices}
        for budget in (768, 150, 10):
            for rows in (1, 2, 3, len(indices)):
                with mock.patch.object(modeltrain, "POSITION_BUDGET", budget):
                    chunks = length_chunks(self.train_split, indices, rows)
                self.assertEqual(sorted(i for c in chunks for i in c), sorted(indices))
                for chunk in chunks:
                    self.assertTrue(1 <= len(chunk) <= rows)
                    if len(chunk) > 1:
                        self.assertLessEqual(len(chunk) * max(length[i] for i in chunk), budget)
                flat = [length[i] for c in chunks for i in c]
                self.assertEqual(flat, sorted(flat))

    def args(self, name, steps, **changes):
        values = dict(
            data=str(self.data), config=str(self.config_path), output=str(self.root / name),
            device="cpu", precision="float32", steps=steps, batch=4, accumulate=2, lr=0.001,
            warmup=2, seed=13, eval_every=2, eval_limit=4, resume=None, initialize=None,
            microbatch=None, checkpoint_seconds=0,
        )
        return argparse.Namespace(**(values | changes))

    def metrics(self, name):
        return [json.loads(line) for line in
                (self.root / name / "metrics.jsonl").read_text().splitlines()]

    def test_memory_deferral_micro_batch_caps_rows_with_the_same_tokens(self):
        sizes = []

        def recording(dataset, indices, device):
            sizes.append(len(indices))
            return batch(dataset, indices, device)

        train(self.args("full", 3))
        with mock.patch.object(modeltrain, "batch", recording):
            train(self.args("small", 3, microbatch=2))
        self.assertTrue(sizes and max(sizes) <= 2)
        full, small = self.metrics("full"), self.metrics("small")
        for name in ("tokens", "target_tokens"):
            self.assertEqual([r[name] for r in small], [r[name] for r in full])
        replay = count_tokens(self.data, 96, 3, 4, 2, 13)
        self.assertEqual(sum(r["tokens"] for r in full), replay["tokens"])
        self.assertEqual(sum(r["target_tokens"] for r in full), replay["target_tokens"])
        for a, b in zip(full, small):
            self.assertAlmostEqual(a["train_nll"], b["train_nll"], delta=1e-5 * a["train_nll"])
        first, _ = load_checkpoint(self.root / "full/step-000000003.pt", torch.device("cpu"))
        second, _ = load_checkpoint(self.root / "small/step-000000003.pt", torch.device("cpu"))
        for a, b in zip(first.parameters(), second.parameters()):
            torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-6)

    def test_graph_train_eval_stays_within_the_graph_batch_limit(self):
        config = self.root / "graph.json"
        config.write_text(json.dumps({"kind": "graph", "context": 96, "spec": GRAPH_SPEC}))
        train(self.args("graph", 1, config=str(config), batch=8, accumulate=2, train_eval=True))
        record = self.metrics("graph")[-1]
        self.assertEqual(record["train"]["examples"], len(self.train_split))
        self.assertTrue(math.isfinite(record["train"]["nll"]))

    def test_session_steps_cap_rows_at_the_batch(self):
        settings = {"batch": 2, "accumulate": 3, "lr": 0.002, "warmup": 2, "seed": 41,
                    "precision": "float32"}
        sizes = []

        def recording(dataset, indices, device):
            sizes.append(len(indices))
            return batch(dataset, indices, device)

        session = TrainingSession.create(asdict(self.config), str(self.data), settings)
        try:
            with mock.patch.object(modeltrain, "batch", recording):
                losses = session.train_steps(2)
        finally:
            session.close()
        self.assertEqual(len(losses), 2)
        self.assertTrue(all(math.isfinite(v) and v > 0 for v in losses))
        self.assertEqual(sum(sizes), 2 * 6)
        self.assertLessEqual(max(sizes), 2)

    def test_checkpoint_digest_is_computed_while_writing(self):
        model = Model(self.config)
        optimizer = torch.optim.AdamW(model.parameters())
        path = self.root / "direct.pt"
        digest = save_checkpoint(path, model, optimizer, 0, "0" * 64, {},
                                 torch.Generator().manual_seed(1))
        self.assertEqual(digest, file_digest(path))
        load_checkpoint(path, torch.device("cpu"))

    def run_clocked(self, name, steps, eval_every, every, control=None):
        clock = FakeClock()
        fake_time = types.SimpleNamespace(monotonic=clock.monotonic, time=time.time)
        patches = [mock.patch.object(modeltrain, "time", fake_time)]
        if control:
            patches.append(mock.patch.object(modeltrain, "TrainingControl", control(clock)))
        for patch in patches:
            patch.start()
        try:
            train(self.args(name, steps, eval_every=eval_every, checkpoint_seconds=every))
        finally:
            for patch in reversed(patches):
                patch.stop()
        records = self.metrics(name)
        for record in records:
            if "checkpoint" in record:
                self.assertEqual(record["sha256"],
                                 file_digest(self.root / name / record["checkpoint"]))
        return sorted(int(p.stem.split("-")[1]) for p in (self.root / name).glob("step-*.pt"))

    def test_stream_timer_restarts_after_eval_checkpoints(self):
        # Two steps plus an evaluation take less than the interval: no extra files.
        self.assertEqual(self.run_clocked("close", 6, eval_every=2, every=2.5), [2, 4, 6])
        # Far-apart evaluations: the timer still streams in between.
        self.assertEqual(self.run_clocked("apart", 6, eval_every=100, every=2.5), [3, 6])

    def test_stream_timer_restarts_after_a_pause_checkpoint(self):
        def pausing(clock):
            class Control:
                def __init__(self, root=None, gpu=False):
                    pass

                @contextmanager
                def signals(self):
                    yield self

                def status(self, *args):
                    pass

                def boundary(self, step, checkpoint):
                    if step == 2:
                        checkpoint()
                        clock.now += 100.0  # a long (thermal) pause
                    return False

            return Control

        self.assertEqual(self.run_clocked("paused", 6, eval_every=100, every=3.5,
                                          control=pausing), [2, 6])


if __name__ == "__main__":
    unittest.main()

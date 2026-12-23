"""Pass 3 compute items: the same bytes as the code before them, which is
copied here as the reference where it changed.

phasen-2 (a): torch.utils.checkpoint imported only when used.
phasen-3 + denken-2: the review, calibrate, evaluation and generation loops
with fewer host syncs and kernel launches (sub-items 1-7); every report,
calibrated.pt and generated token stays that of 022ed36."""

import contextlib
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ugin.common import canonical

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch
    from test_opt024_core import random_model
    from test_opt024_train import GRAPH_SPEC
    from test_opt025_train import sha, train_family
    from torch.nn import functional as F

    from ugin import lessonworker as lw
    from ugin import modelcore, modeltrain
    from ugin.modelbundle import export_bundle
    from ugin.modelcore import BOS, EOS, PAD, VOCAB, Model, ModelConfig
    from ugin.modeldata import (
        RECALL_TYPES,
        Dataset,
        balanced_indices,
        domain_indices,
        file_digest,
        prepare,
    )
    from ugin.modeltrain import (
        batch,
        evaluate,
        exact_hits,
        save_checkpoint,
    )
    from ugin.modeltypes import build_model, configuration
    from ugin.verbund import PLANNING
else:  # a class base below; its tests are skipped without torch
    Model = object


# --- phasen-2 (a) -----------------------------------------------------------


def old_model_forward(self, tokens):
    """Model.forward before phasen-2 (a), with the module-level import."""
    from torch.utils.checkpoint import checkpoint

    if tokens.ndim != 2 or not 1 <= tokens.shape[1] <= self.config.context:
        raise ValueError("Sequence outside configured context")
    x = self.embedding(tokens)
    for block in self.blocks:
        x = (
            checkpoint(block, x, use_reentrant=False)
            if self.training and self.config.checkpoint_blocks
            else block(x)
        )
    return F.linear(self.norm(x), self.embedding.weight)


@unittest.skipUnless(TORCH, "Optional model training dependency is not installed")
class LazyCheckpointImportTests(unittest.TestCase):
    def test_model_only_processes_do_not_import_sympy(self):
        root = Path(__file__).resolve().parents[1]
        code = ("import sys, ugin.lessonworker, ugin.modeltrain, ugin.modelworker; "
                "print('sympy' in sys.modules)")
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                env=dict(os.environ, PYTHONPATH=str(root)), timeout=300)
        self.assertEqual(result.stdout.strip(), "False", result.stderr[-2000:])
        self.assertFalse(hasattr(modelcore, "checkpoint"))

    def test_checkpointed_training_is_bitwise_unchanged(self):
        torch.set_num_threads(1)
        results = []
        for forward in (Model.forward, old_model_forward):
            torch.manual_seed(3)
            model = Model(ModelConfig(width=32, layers=2, heads=4, context=40,
                                      checkpoint_blocks=True)).train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
            losses = []
            with mock.patch.object(Model, "forward", forward):
                for _ in range(3):
                    tokens = torch.randint(0, VOCAB, (3, 40))
                    logits = model(tokens)
                    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB),
                                           tokens[:, 1:].reshape(-1))
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    losses.append(loss.detach())
            results.append(losses + [p.detach().clone() for p in model.parameters()])
        for new, old in zip(*results):
            self.assertTrue(torch.equal(new, old))


# --- phasen-3 + denken-2 ----------------------------------------------------
# The inference loops as of 022ed36, kept verbatim as references.


def old_batch(dataset, indices, device):
    rows = [dataset[i] for i in indices]
    length = max(len(row[0]) for row in rows)
    x = torch.full((len(rows), length), 258, dtype=torch.long, device=device)
    y = torch.full_like(x, -100)
    for i, (tokens, labels, _) in enumerate(rows):
        x[i, : len(tokens)] = torch.tensor(tokens, device=device)
        y[i, : len(labels)] = torch.tensor(labels, device=device)
    return x, y


def old_block_forward(self, x):
    batch, length, width = x.shape
    q, k, v = (
        self.qkv(self.norm1(x))
        .view(batch, length, 3, self.heads, width // self.heads)
        .permute(2, 0, 3, 1, 4)
        .unbind(0)
    )
    attended = F.scaled_dot_product_attention(
        modelcore.rotate(q), modelcore.rotate(k), v, is_causal=True
    )
    x = x + self.attention_out(
        attended.transpose(1, 2).reshape(batch, length, width)
    )
    normalized = self.norm2(x)
    return x + self.down(F.silu(self.gate(normalized)) * self.up(normalized))


def old_block_decode(self, x, cache, table):
    batch, length, width = x.shape
    q, k, v = (
        self.qkv(self.norm1(x))
        .view(batch, length, 3, self.heads, width // self.heads)
        .permute(2, 0, 3, 1, 4)
        .unbind(0)
    )
    q, k = modelcore.rotate(q, table), modelcore.rotate(k, table)
    if cache is not None:
        k, v = torch.cat((cache[0], k), dim=2), torch.cat((cache[1], v), dim=2)
    attended = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
    x = x + self.attention_out(
        attended.transpose(1, 2).reshape(batch, length, width)
    )
    normalized = self.norm2(x)
    return x + self.down(F.silu(self.gate(normalized)) * self.up(normalized)), (k, v)


def old_generate(self, tokens, max_new=128):
    with torch.no_grad():
        if type(max_new) is not int or max_new < 0:
            raise ValueError("Invalid generation length")
        self.eval()
        values = list(tokens)
        if not values or len(values) > self.config.context:
            raise ValueError("Prompt outside context")
        device = self.embedding.weight.device
        cos, sin = modelcore.rope(
            self.config.context, self.config.width // self.config.heads, device
        )
        caches = [None] * len(self.blocks)
        feed = values
        # No silent left truncation: a longer context requires an explicit config.
        for _ in range(min(max_new, self.config.context - len(values) + 1)):
            start = len(values) - len(feed)
            table = cos[start : len(values)], sin[start : len(values)]
            x = self.embedding(torch.tensor([feed], device=device))
            for index, block in enumerate(self.blocks):
                x, caches[index] = block.decode(x, caches[index], table)
            logits = F.linear(self.norm(x), self.embedding.weight)[0, -1].float()
            logits[BOS], logits[PAD] = -torch.inf, -torch.inf
            token = int(logits.argmax())
            values.append(token)
            if token == EOS:
                break
            feed = [token]
        return values[len(tokens) :]


@contextlib.contextmanager
def old_code():
    """batch, Block and Model.generate as of 022ed36 (old_evaluate and the
    other copies below call old_batch themselves)."""
    with (
        mock.patch.object(modeltrain, "batch", old_batch),  # also _batched_sums'
        mock.patch.object(modelcore.Block, "forward", old_block_forward),
        mock.patch.object(modelcore.Block, "decode", old_block_decode),
        mock.patch.object(Model, "generate", old_generate),
    ):
        yield


def old_evaluate(model, dataset, limit=128, exact=False, indices=None, misses=True,
                 batched=False):
    with torch.no_grad():
        if type(limit) is not int or limit <= 0:
            raise ValueError("Evaluation limit must be positive")
        if batched and exact:
            raise ValueError("Batched evaluation is NLL only")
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
        sums = modeltrain._batched_sums(model, dataset, indices, device) if batched else {}
        for index in indices:
            if batched:
                value, tokens = sums[index]
            else:
                x, y = old_batch(dataset, [index], device)
                selected = y != -100
                scores, expected = model(x)[selected].float(), y[selected]
                value = F.cross_entropy(scores, expected, reduction="sum")
                tokens = int(selected.sum())
            if not math.isfinite(float(value)):
                raise ValueError("Nonfinite evaluation loss")
            row = dataset[index][2]
            hit = 0
            if exact:
                # Greedy generation reproduces the reference exactly when each
                # reference token is the argmax after the ones before it (as in
                # exact_hits); a miss is generated from its first wrong token on.
                scores[:, [BOS, PAD]] = -torch.inf
                wrong = (scores.argmax(-1) != expected).tolist()
                hit = int(not any(wrong))
                if not hit and misses:
                    reference, first = list(row["answer"].encode()) + [EOS], wrong.index(True)
                    generated = reference[:first] + model.generate(
                        row["prefix"] + reference[:first], len(reference) - first
                    )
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


def old_exact_hits(model, dataset, indices):
    with torch.no_grad():
        model.eval()
        device = model.embedding.weight.device
        hits = 0
        for start in range(0, len(indices), 32):
            x, y = old_batch(dataset, indices[start : start + 32], device)
            logits = model(x).float()
            logits[..., [BOS, PAD]] = -torch.inf
            wrong = (logits.argmax(-1) != y) & (y != -100)
            hits += int((~wrong.any(1)).sum())
        return hits


def old_few_shot(model, training, validation, limit=12):
    with torch.no_grad():
        examples = {}
        for index in range(len(training)):
            row = training[index][2]
            examples.setdefault(row["domain"], row)
        result = {
            "evaluated": 0,
            "without_demonstration_exact": 0,
            "one_demonstration_exact": 0,
            "demonstrations_from": "train",
            "questions_from": "validation",
            "weights_updated": False,
        }
        count = min(limit, len(validation))
        for i in range(count):
            row = validation[i * len(validation) // count][2]
            example = examples.get(row["domain"])
            if not example or example["family"] == row["family"]:
                continue
            demonstration = [*example["prefix"], *example["answer"].encode(), 10]
            contextual = demonstration + row["prefix"][1:]
            target = [*row["answer"].encode(), 257]
            if len(contextual) + len(target) > model.config.context:
                continue
            result["evaluated"] += 1
            result["without_demonstration_exact"] += int(
                model.generate(row["prefix"], len(target)) == target
            )
            result["one_demonstration_exact"] += int(
                model.generate(contextual, len(target)) == target
            )
        return result


def old_calibrate(checkpoint, data, output, device="cpu", limit=384):
    with torch.no_grad():
        model, state = modeltrain.load_checkpoint(checkpoint, device)
        if state["data_sha256"] != lw.file_digest(data):
            raise ValueError("Curriculum candidate/data mismatch")
        model.eval()
        temperature = 1.0
        if hasattr(model, "norm"):  # graph models have no single output scale
            dataset = lw.Dataset(data, "validation", model.config.context)
            try:
                pairs = []
                for index in lw.balanced_indices(dataset, limit):
                    x, y = old_batch(dataset, [index], model.embedding.weight.device)
                    pairs.append((model(x)[y != -100].float(), y[y != -100]))
            finally:
                dataset.close()

            def loss(value):
                # One device sync per temperature, not one per row; the same
                # per-row sums, added as Python floats in the same order.
                sums = [torch.nn.functional.cross_entropy(logits / value, target,
                                                          reduction="sum")
                        for logits, target in pairs]
                return sum(torch.stack(sums).tolist()) if sums else 0

            temperature = min(lw.TEMPERATURES, key=lambda value: (loss(value), abs(value - 1)))
            model.norm.weight.div_(temperature)
        lw.save_checkpoint(Path(output), model, None, state["step"], state["data_sha256"],
                           state["settings"], torch.Generator().manual_seed(271))
        return {"temperature": temperature, "checkpoint_sha256": lw.file_digest(output)}


CONTEXT = 96


def write_review_data(root):
    """Answers, taught facts (recall), plain text up to the full context and
    plan steps, so every review section runs."""
    rows = [
        dict(domain="Mathematik" if n % 2 else "Sprache",
             question=f"{n}*7?" + " bitte" * (n % 5), answer=str(n * 7), family=f"opt-{n}")
        for n in range(80)
    ]
    rows += [dict(domain="Sprache", question=f"Was ist Fakt {n}?", answer=f"Fakt{n}",
                  family=f"wissen:fakt-{n}") for n in range(12)]
    rows += [dict(domain="Sprache", question="", answer=text, family=train_family(f"text{n}"))
             for n, text in enumerate(("a", "lang " * 9, "x" * (CONTEXT - 1)))]
    rows += [dict(domain=PLANNING, question=f"Plane Aufgabe {n}.", answer=f"Mathematik: {n}+1",
                  family=f"plan-{n}") for n in range(40)]
    source = root / "data.jsonl"
    source.write_text("".join(
        json.dumps(row | {"provenance": "synthetic test", "license": "local test"}) + "\n"
        for row in rows))
    data = root / "data.sqlite"
    prepare(source, data, CONTEXT)
    return data


def noisy(model, seed):
    """Confident and mostly wrong, as after a little training; often wants
    BOS or PAD, so their masking matters."""
    torch.manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim == 2:
                parameter.normal_(0, 0.2)
        model.embedding.weight[[BOS, PAD]] *= 3
    return model.eval()


class Oracle(Model):
    """Knows the answers of some rows when it reads them whole (teacher
    forcing): exact hits, and misses whose first wrong token comes later,
    without training. ``poison``: rows of that length give NaN logits."""

    known: dict = {}
    poison = None

    def forward(self, tokens):
        logits = super().forward(tokens)
        if tokens.shape[1] == self.poison:
            return logits * math.nan
        for b, row in enumerate(tokens.tolist()):
            while row and row[-1] == PAD:
                row.pop()
            start, targets = self.known.get(tuple(row), (0, ()))
            for position, target in enumerate(targets, start):
                logits[b, position, target] += 1000.0
        return logits


def devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@unittest.skipUnless(TORCH, "Optional model training dependency is not installed")
class InferenceLoopTests(unittest.TestCase):
    """New code against the 022ed36 copies above: the same reports, failure
    texts, NLL bits, calibrated.pt and tokens, on CPU and (when present)
    CUDA."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = Path(cls.folder.name)
        cls.data = write_review_data(cls.root)
        cls.validation = Dataset(cls.data, "validation", CONTEXT)
        cls.training = Dataset(cls.data, "train", CONTEXT)
        cls.config = ModelConfig(width=32, layers=2, heads=4, context=CONTEXT, expansion=2,
                                 checkpoint_blocks=False)
        known = {}
        for dataset in (cls.validation, cls.training):
            for index in range(len(dataset)):
                tokens, labels, row = dataset[index]
                start = len(row["prefix"]) - 1
                if index % 3 < 2:  # whole answers, the first half, or unknown
                    answer = labels[start:]
                    known[tuple(tokens)] = (start, answer[: len(answer) // (1 + index % 3)])
        cls.oracle = noisy(Oracle(cls.config), 5)
        cls.oracle.known = known
        cls.graph = noisy(build_model(configuration({"kind": "graph", "context": CONTEXT,
                                                     "spec": GRAPH_SPEC})), 6)
        cls.checkpoints, cls.bundles = {}, {}
        for name, seed in (("a", 7), ("b", 8)):
            model = noisy(Model(cls.config), seed)
            model.training_history, model.history_complete = [], True
            cls.checkpoints[name] = cls.root / f"{name}.pt"
            save_checkpoint(cls.checkpoints[name], model, None, 3, file_digest(cls.data),
                            {"seed": 5}, torch.Generator().manual_seed(1))
            cls.bundles[name] = cls.root / f"{name}.npz"
            export_bundle(model, cls.bundles[name], name * 64)

    @classmethod
    def tearDownClass(cls):
        cls.validation.close()
        cls.training.close()
        cls.folder.cleanup()

    def output(self, name):
        return self.root / f"{name}-{len(list(self.root.iterdir()))}"

    def models(self, device):
        return (("oracle", self.oracle.to(device)), ("graph", self.graph.to(device)))

    def assertSame(self, new, old):
        self.assertEqual(new, old)
        self.assertEqual(canonical(new), canonical(old))  # every float bit for bit

    def test_batch_gives_the_old_tensors(self):
        for device in devices():
            for indices in ([0], [3, 1, 2], list(range(0, len(self.training), 7))):
                for where in (device, torch.device(device)):
                    new, old = batch(self.training, indices, where), old_batch(
                        self.training, indices, where)
                    for a, b in zip(new, old):
                        self.assertEqual((a.dtype, a.device, a.shape), (b.dtype, b.device, b.shape))
                        self.assertTrue(torch.equal(a, b))

    def test_evaluate_gives_the_old_reports(self):
        cases = [
            (self.validation, balanced_indices(self.validation, 24)),
            (self.training, balanced_indices(self.training, 16, RECALL_TYPES)),
            (self.validation, None),
        ]
        options = [dict(exact=True), dict(exact=True, misses=False), {}, dict(batched=True)]
        for device in devices():
            for (name, model), (dataset, indices), option in (
                (m, c, o) for m in self.models(device) for c in cases for o in options
            ):
                if name == "graph" and option.get("batched"):
                    continue  # graphs keep their own batch limit (no batched path)
                with self.subTest(device=device, model=name, split=dataset.split, **option):
                    limit = len(indices) if indices else 20
                    new = evaluate(model, dataset, limit, indices=indices, **option)
                    with old_code():
                        old = old_evaluate(model, dataset, limit, indices=indices, **option)
                    self.assertSame(new, old)
                    if name == "oracle" and option == dict(exact=True) and indices:
                        # Hits, and misses generated from a later first wrong token.
                        self.assertGreater(new["exact"], 0)
                        self.assertTrue(new["failures"])
                        self.assertTrue(any(f["generated"][:1] == f["reference"][:1]
                                            for f in new["failures"]))

    def test_a_nonfinite_row_fails_at_the_same_row(self):
        indices = balanced_indices(self.validation, 24)
        lengths = [len(self.validation[i][0]) for i in indices]
        at = next(k for k in range(4, len(indices)) if lengths[k] not in lengths[:k])
        for device in devices():
            model = noisy(Oracle(self.config), 5).to(device)
            model.known, model.poison = self.oracle.known, lengths[at]
            asked = []
            for code, function in ((contextlib.nullcontext, evaluate), (old_code, old_evaluate)):
                calls = []
                with code():
                    generate = Model.generate

                    def recording(self, tokens, max_new=128, calls=calls, generate=generate):
                        calls.append((list(tokens), max_new))
                        return generate(self, tokens, max_new)

                    with (
                        mock.patch.object(Model, "generate", recording),
                        self.assertRaisesRegex(ValueError, "^Nonfinite evaluation loss$"),
                    ):
                        function(model, self.validation, 24, exact=True, indices=indices)
                asked.append(calls)
            self.assertEqual(asked[0], asked[1])
            self.assertTrue(asked[0])  # misses before the failing row were generated

    def test_exact_hits_and_few_shot_give_the_old_counts(self):
        planned = domain_indices(self.validation, PLANNING)
        self.assertGreaterEqual(len(planned), 8)
        for device in devices():
            for name, model in self.models(device):
                indices = planned if name == "oracle" else planned[:8]  # the graph batch limit
                new = exact_hits(model, self.validation, indices)
                new_shot = lw.few_shot(model, self.training, self.validation)
                with old_code():
                    old = old_exact_hits(model, self.validation, indices)
                    old_shot = old_few_shot(model, self.training, self.validation)
                self.assertEqual(new, old)
                self.assertSame(new_shot, old_shot)
                self.assertGreater(new_shot["evaluated"], 0)
            self.assertGreater(exact_hits(self.oracle, self.validation, planned), 0)

    def test_calibrate_and_review_write_the_old_files(self):
        old_functions = (
            mock.patch.object(lw, "evaluate", old_evaluate),
            mock.patch.object(lw, "exact_hits", old_exact_hits),
            mock.patch.object(lw, "few_shot", old_few_shot),
        )
        for device in devices():
            calibrated = []
            for kind in ("new", "old"):
                path = self.output(f"calibrated-{kind}")
                torch.manual_seed(0)
                if kind == "new":
                    result = lw.calibrate(self.checkpoints["a"], self.data, path, device=device)
                else:
                    with old_code():
                        result = old_calibrate(self.checkpoints["a"], self.data, path,
                                               device=device)
                calibrated.append((result, sha(path)))
            self.assertEqual(calibrated[0], calibrated[1])
            self.assertNotEqual(calibrated[0][0]["temperature"], 1.0)
            for nll_only in (False, True):
                reports = []
                for kind in ("new", "old"):
                    path = self.output(f"review-{kind}")
                    with contextlib.ExitStack() as stack:
                        if kind == "old":
                            stack.enter_context(old_code())
                            for patch in old_functions:
                                stack.enter_context(patch)
                        lw.review(self.checkpoints["a"], self.data, path,
                                  baseline=self.bundles["b"], limit=24, device=device,
                                  nll_only=nll_only)
                    reports.append(path.read_bytes())
                self.assertEqual(reports[0], reports[1])
                report = json.loads(reports[0])
                self.assertTrue(report["candidate"]["failures"] or nll_only)
                self.assertTrue(nll_only or (report["planning"] and report["recall"]))

    def test_generate_gives_the_old_tokens(self):
        for device, count in (("cpu", 200), ("cuda", 60)):
            if device not in devices():
                continue
            for model in (random_model(device=device), random_model(context=16, seed=9,
                                                                     device=device)):
                context = model.config.context
                rng = random.Random(3)
                ended = 0
                for case in range(count):
                    length = ([1, 2, context - 1, context][case] if case < 4
                              else rng.randint(1, context))
                    tokens = [rng.randrange(VOCAB) for _ in range(length)]
                    max_new = rng.choice([rng.randint(0, context + 2), 128])
                    new = model.generate(tokens, max_new)
                    with old_code():
                        old = model.generate(tokens, max_new)
                    self.assertEqual(new, old, (device, case, length, max_new))
                    ended += bool(new) and new[-1] == EOS
                self.assertGreater(ended, 0)

    def test_block_inference_gives_the_old_values(self):
        configs = [
            (ModelConfig(width=32, layers=1, heads=4, context=64, expansion=2,
                         checkpoint_blocks=False),
             [(1, n) for n in range(1, 65)] + [(32, n) for n in (1, 2, 17, 63, 64)]),
            # The live shape: width 384, 24 heads of 16.
            (ModelConfig(width=384, layers=1, heads=24, context=256, expansion=3,
                         checkpoint_blocks=False),
             [(1, 1), (1, 2), (1, 255), (1, 256), (32, 1), (32, 16)]),
        ]
        for device in devices():
            for config, shapes in configs:
                torch.manual_seed(11)
                block = modelcore.Block(config).to(device)
                cos, sin = modelcore.rope(config.context, config.width // config.heads, device)
                for size, length in shapes:
                    x = torch.randn(size, length, config.width, device=device)
                    step = torch.randn(size, 1, config.width, device=device)
                    for mode in (torch.no_grad, torch.inference_mode):
                        with mode():
                            table = cos[:length], sin[:length]
                            values = [block(x), *block.decode(x, None, table)]
                            references = [old_block_forward(block, x),
                                          *old_block_decode(block, x, None, table)]
                            if length < config.context:  # one more token on the cache
                                after = cos[length : length + 1], sin[length : length + 1]
                                values += block.decode(step, values[2], after)
                                references += old_block_decode(block, step, references[2],
                                                               after)
                        flat = [t for v in values for t in (v if isinstance(v, tuple) else [v])]
                        old = [t for v in references
                               for t in (v if isinstance(v, tuple) else [v])]
                        for a, b in zip(flat, old, strict=True):
                            self.assertTrue(torch.equal(a, b), (device, config.width, size,
                                                                length, mode.__name__))
                # Training keeps its path: the same forward and gradients.
                x = torch.randn(3, 17, config.width, device=device, requires_grad=True)
                grads = []
                for forward in (modelcore.Block.forward, old_block_forward):
                    block.zero_grad()
                    x.grad = None
                    out = forward(block, x)
                    (out * torch.linspace(-1, 1, out.numel(), device=device).view_as(out)
                     ).sum().backward()
                    grads.append([out.detach(), x.grad] + [p.grad for p in block.parameters()])
                for a, b in zip(*grads):
                    self.assertTrue(torch.equal(a, b))

    def test_training_after_evaluating_and_generating_is_unchanged(self):
        """In inference mode, nothing cached may later be saved for backward
        (RoPE tables are built outside it): the same training as before."""
        for device in devices():
            for kind in ("model", "graph"):
                results = []
                for code, function in ((contextlib.nullcontext, evaluate),
                                       (old_code, old_evaluate)):
                    modelcore._ROPE.clear()
                    torch.manual_seed(4)
                    model = (Model(ModelConfig(width=32, layers=2, heads=4, context=CONTEXT,
                                               checkpoint_blocks=True))
                             if kind == "model" else
                             build_model(configuration({"kind": "graph", "context": CONTEXT,
                                                        "spec": GRAPH_SPEC})))
                    model.to(device)
                    with code():
                        function(model, self.validation, 6, exact=True)
                        model.generate([BOS, 65, 66], 5)
                    self.assertFalse(any(t.is_inference()
                                         for pair in modelcore._ROPE.values() for t in pair))
                    model.train()
                    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
                    for start in (0, 4, 8):
                        x, y = batch(self.training, list(range(start, start + 4)), device)
                        F.cross_entropy(model(x).flatten(0, 1), y.flatten(),
                                        ignore_index=-100).backward()
                        optimizer.step()
                        optimizer.zero_grad()
                    results.append([p.detach().clone() for p in model.parameters()])
                for a, b in zip(*results):
                    # CUDA graph training differs by ~4e-7 between two runs of identical code.
                    same = (torch.equal(a, b) if device == "cpu"
                            else torch.allclose(a, b, rtol=0, atol=1e-5))
                    self.assertTrue(same, (device, kind))

    def test_the_loops_run_in_inference_mode(self):
        """Sub-item 7: every forward and loss of evaluate, exact_hits,
        few_shot, generate and calibrate's fit; calibrate divides a normal
        parameter."""
        seen = []
        forward, decode, div = Model.forward, modelcore.Block.decode, torch.Tensor.div_
        loss = F.cross_entropy

        def recording(function, kind):
            def call(*args, **kwargs):
                seen.append((kind, torch.is_inference_mode_enabled()))
                return function(*args, **kwargs)
            return call

        def dividing(tensor, value):
            seen.append(("div_", torch.is_inference_mode_enabled(), tensor.is_inference()))
            return div(tensor, value)

        model = noisy(Model(self.config), 5)
        indices = balanced_indices(self.validation, 8)
        with (
            mock.patch.object(Model, "forward", recording(forward, "forward")),
            mock.patch.object(modelcore.Block, "decode", recording(decode, "decode")),
            mock.patch.object(F, "cross_entropy", recording(loss, "loss")),
        ):
            evaluate(model, self.validation, 8, exact=True, indices=indices)
            exact_hits(model, self.validation, indices)
            lw.few_shot(model, self.training, self.validation)
            model.generate([BOS, 65], 3)
            with mock.patch.object(torch.Tensor, "div_", dividing):
                lw.calibrate(self.checkpoints["a"], self.data, self.output("mode"), limit=8)
        self.assertEqual({entry[0] for entry in seen}, {"forward", "decode", "loss", "div_"})
        # evaluate's, then calibrate's for every temperature (the same rows)
        self.assertEqual(sum(entry[0] == "loss" for entry in seen),
                         len(indices) * (1 + len(lw.TEMPERATURES)))
        self.assertTrue(all(entry[1] for entry in seen if entry[0] != "div_"))
        self.assertIn(("div_", False, False), seen)


if __name__ == "__main__":
    unittest.main()

"""Owner-operated offline trainer; never grants rights or promotes checkpoints."""

import argparse
import functools
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .common import atomic_write, canonical
from .modelbundle import validate_history
from .modelcore import BOS, EOS, PAD, Model, cuda_blocking_sync
from .modeldata import Dataset, file_digest, prepare, prompt
from .modeltypes import build_model, configuration
from .resourceguard import MEMORY_EXIT_CODE
from .traincontrol import TrainingControl


@contextmanager
def run_lock(output):
    lock = output / "run.lock"
    lock.mkdir()  # Atomic on Windows and Linux. Stale locks require owner inspection.
    try:
        yield
    finally:
        lock.rmdir()


def batch(dataset, indices, device):
    rows = [dataset[i] for i in indices]
    length = max(len(row[0]) for row in rows)
    # Built on the host and copied once, on CUDA from pinned memory without
    # waiting, instead of two blocking copies per row.
    x = torch.full((len(rows), length), 258, dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, (tokens, labels, _) in enumerate(rows):
        x[i, : len(tokens)] = torch.tensor(tokens)
        y[i, : len(labels)] = torch.tensor(labels)
    if torch.device(device).type == "cuda":
        x, y = x.pin_memory(), y.pin_memory()
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def draw_indices(generator, size, batch, accumulate, focus_indices=()):
    """The training rows of one update, drawn exactly as every trainer does.

    The generator call order is part of the checkpoint contract (exact
    resume) and must never change: one draw of ``batch * accumulate`` rows,
    then, with a focus domain, how many of them come from it, which, and a
    permutation.
    """
    indices = torch.randint(size, (batch * accumulate,), generator=generator).tolist()
    if focus_indices:
        count = (
            len(indices) // 2
            if len(indices) > 1
            else int(torch.randint(2, (1,), generator=generator).item())
        )
        picks = torch.randint(len(focus_indices), (count,), generator=generator).tolist()
        indices[:count] = [focus_indices[i] for i in picks]
        order = torch.randperm(len(indices), generator=generator).tolist()
        indices = [indices[i] for i in order]
    return indices


TRAIN_EVAL_LIMIT = 1024


@functools.lru_cache(maxsize=4)
def _pass_order(seed, stream, number, size):
    mixed = (seed * 1_000_003 + number * 2 + stream) % 2**63
    return torch.randperm(size, generator=torch.Generator().manual_seed(mixed)).tolist()


def epoch_indices(seed, step, size, batch, accumulate, focus_indices=()):
    """The rows of update ``step`` (1-based) under the epoch sampler.

    Passes over the train split without replacement, each in its own fixed
    order derived from the seed, so the rows follow from (seed, step) alone
    and an exact resume needs no sampler state. With a focus domain half of
    every update (every other update at one row) comes from separate passes
    over the focus rows.
    """
    count = batch * accumulate
    if focus_indices:
        focus, before = (
            (count // 2, (step - 1) * (count // 2)) if count > 1 else (step % 2, step // 2)
        )
    else:
        focus, before = 0, 0
    done = (step - 1) * count - before

    def take(stream, total, number, start):
        return [
            _pass_order(seed, stream, k // total, total)[k % total]
            for k in range(start, start + number)
        ]

    rows = take(0, size, count - focus, done)
    return rows + [focus_indices[i] for i in take(1, len(focus_indices), focus, before)]


def learning_rate(base, step, steps, warmup, schedule="constant"):
    """Linear warmup; "cosine" then decays to 10 % of the rate at the last step."""
    rate = base * min(1.0, step / max(1, warmup))
    if schedule == "cosine" and step > warmup:
        progress = (step - warmup) / max(1, steps - warmup)
        rate *= 0.1 + 0.45 * (1 + math.cos(math.pi * progress))
    return rate


class StagedRows:
    """Every train row on the training device, read once per run: an update
    gathers its micro-batches there (one index copy each) instead of reading
    every row from SQLite and copying it with a blocking host-to-device copy.
    The tensors equal batch()'s and the weights accumulate_gradients' own."""

    def __init__(self, dataset, weight_of, device):
        self.device = device
        self.length, self.targets = [], []
        x = torch.full((len(dataset), dataset.context), 258, dtype=torch.int16)
        y = torch.full_like(x, -100)
        for i in range(len(dataset)):
            tokens, labels, _ = dataset[i]
            self.length.append(len(tokens))
            self.targets.append(sum(t != -100 for t in labels))
            x[i, : len(tokens)] = torch.tensor(tokens, dtype=torch.int16)
            y[i, : len(labels)] = torch.tensor(labels, dtype=torch.int16)
        width = max(self.length)
        self.x = x[:, :width].contiguous().to(device)
        self.y = y[:, :width].contiguous().to(device)
        self.weight = torch.tensor([weight_of[i] for i in range(len(dataset))]).to(device)

    def batch(self, indices):
        index = torch.tensor(indices)
        if self.device.type == "cuda":
            index = index.pin_memory().to(self.device, non_blocking=True)
        width = max(self.length[i] for i in indices)
        return self.x[index, :width].long(), self.y[index, :width].long(), self.weight[index]


# A run that draws at least this many epochs of rows stages them (core and
# expert trainers); the short strategy pilots would not earn the reading back.
STAGE_EPOCHS = 1


def step_tokens(dataset, indices, batch, staged=None):
    """(input positions incl. padding, target tokens) of one update.

    Positions are counted per logical batch of ``batch`` rows (the padded
    tensor the update rule defines), independent of an execution micro-batch,
    so the measure belongs to the procedure and can be replayed without a
    model.
    """
    if staged:
        lengths = [staged.length[i] for i in indices]
        targets = sum(staged.targets[i] for i in indices)
    else:
        rows = [dataset[i] for i in indices]
        lengths = [len(tokens) for tokens, _, _ in rows]
        targets = sum(sum(t != -100 for t in labels) for _, labels, _ in rows)
    positions = sum(
        len(lengths[o : o + batch]) * max(lengths[o : o + batch])
        for o in range(0, len(lengths), batch)
    )
    return positions, targets


POSITION_BUDGET = 768


def length_chunks(dataset, indices, rows, staged=None):
    """The execution micro-batches of one update: its rows sorted by length,
    cut greedily to at most ``rows`` rows and POSITION_BUDGET padded
    positions (a longer row runs alone). Same rows, less padding."""
    length = {i: staged.length[i] if staged else len(dataset[i][0]) for i in indices}
    chunks: list[list[int]] = []
    for index in sorted(indices, key=length.__getitem__):
        if (
            not chunks
            or len(chunks[-1]) == rows
            or (len(chunks[-1]) + 1) * length[index] > POSITION_BUDGET
        ):
            chunks.append([])
        chunks[-1].append(index)
    return chunks


def focus_rows(training, focus_domain):
    if not focus_domain:
        return []
    return [
        row[0]
        for row in training.db.execute(
            "SELECT idx FROM samples WHERE split='train' AND domain=? ORDER BY idx",
            (focus_domain,),
        )
    ]


def count_tokens(data, context, steps, batch, accumulate, seed, focus_domain=None):
    """Replay only the sampler of a run (no model): its token totals."""
    if min(steps, batch, accumulate, context) <= 0:
        raise ValueError("Invalid training counts")
    generator = torch.Generator().manual_seed(seed)
    training = Dataset(data, "train", context)
    try:
        focus = focus_rows(training, focus_domain)
        if focus_domain and not focus:
            raise ValueError("Requested focus domain has no training examples")
        tokens = targets = 0
        for _ in range(steps):
            indices = draw_indices(generator, len(training), batch, accumulate, focus)
            positions, count = step_tokens(training, indices, batch)
            tokens, targets = tokens + positions, targets + count
    finally:
        training.close()
    return {"steps": steps, "tokens": tokens, "target_tokens": targets}


def loss_sum(model, x, y):
    logits = model(x)
    selected = y != -100
    return F.cross_entropy(logits[selected].float(), y[selected], reduction="sum"), int(
        selected.sum()
    )


def area_weights(training):
    """Per training row the weight of each of its answer tokens: 1 / the mean
    answer length of its area (domain). Every area then counts by its number
    of rows and, within it, every token the same: 40-byte plans cannot crowd
    out 3-byte answers, and long answers keep their weight in their area."""
    rows: Counter[str] = Counter()
    tokens: Counter[str] = Counter()
    area = {}
    for index, domain, answer in training.db.execute(
        "SELECT idx,domain,answer FROM samples WHERE split='train'"
    ):
        rows[domain] += 1
        tokens[domain] += len(answer.encode()) + 1  # with the end token
        area[index] = domain
    return {index: rows[domain] / tokens[domain] for index, domain in area.items()}


def area_loss(model, x, y, weights):
    """The training objective of one micro-batch: answer-token losses weighted
    per row (``weights``), and their plain sum for the reported NLL."""
    # ignore_index instead of a boolean mask: no device sync per micro-batch.
    losses = F.cross_entropy(
        model(x).flatten(0, 1).float(), y.flatten(), ignore_index=-100, reduction="none"
    ).view_as(y)
    return (losses * weights[:, None]).sum(), losses.sum()


def precision_context(device, precision):
    if precision == "float32":
        return nullcontext()
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        raise ValueError(
            "bfloat16 requires a supported CUDA device; use float32 otherwise"
        )
    return torch.autocast("cuda", dtype=torch.bfloat16)


def accumulate_gradients(model, dataset, indices, rows, weight_of, device,
                         precision="float32", staged=None):
    """The backward passes of one update (length_chunks of at most ``rows``
    rows), normalized by the update's row count; returns the plain
    answer-token loss sum. A nonfinite loss raises before any step."""
    values, sums = [], []
    for chunk in length_chunks(dataset, indices, rows, staged):
        if staged:
            x, y, weights = staged.batch(chunk)
        else:
            x, y = batch(dataset, chunk, device)
            weights = torch.tensor([weight_of[i] for i in chunk], device=device)
        with precision_context(device, precision):
            value, tokens_loss = area_loss(model, x, y, weights)
        (value / len(indices)).backward()
        values.append(value.detach())
        sums.append(tokens_loss.detach())
    # One device sync per update instead of several per micro-batch.
    checked = torch.stack(values + sums).tolist()
    if not all(map(math.isfinite, checked[: len(values)])):
        raise ValueError("Nonfinite loss; update aborted")
    return sum(checked[len(values) :])


def _batched_sums(model, dataset, indices, device):
    """Per row (loss sum, answer tokens) from length-sorted padded chunks of
    32 rows: close to, not bit-identical with, the one-row forwards."""
    sums = {}
    order = sorted(indices, key=lambda i: len(dataset[i][0]))
    for start in range(0, len(order), 32):
        chunk = order[start : start + 32]
        x, y = batch(dataset, chunk, device)
        losses = F.cross_entropy(
            model(x).flatten(0, 1).float(), y.flatten(), ignore_index=-100, reduction="none"
        ).view_as(y)
        sums.update(zip(chunk, zip(losses.sum(1).tolist(), (y != -100).sum(1).tolist())))
    return sums


def _row_sums(model, dataset, indices, device, exact):
    """Per row (loss sum, answer tokens, per answer position whether its
    argmax is wrong (``exact``), row) from the one-row forwards, all queued
    before the first value is read: two device syncs instead of ~8 per row."""
    rows, losses, wrong = [], [], []
    for index in indices:
        item = dataset[index]
        x, y = batch([item], [0], device)  # this row, read once
        # Labels are -100 exactly before the answer, so its positions are
        # known here instead of from a mask; cloned to a fresh tensor as the
        # mask's copy was (CUDA may sum a row differently at another alignment).
        start = len(item[2]["prefix"]) - 1
        scores, expected = model(x)[0, start:].float().clone(), y[0, start:]
        losses.append(F.cross_entropy(scores, expected, reduction="sum"))
        if exact:
            scores[:, BOS] = -torch.inf
            scores[:, PAD] = -torch.inf
            wrong.append(scores.argmax(-1) != expected)
        rows.append((len(item[1]) - start, item[2]))
    values = torch.stack(losses).tolist()
    flags = torch.cat(wrong).tolist() if exact else []
    sums, offset = {}, 0
    for index, value, (tokens, row) in zip(indices, values, rows):
        sums[index] = value, tokens, flags[offset : offset + tokens], row
        offset += tokens
    return sums


@torch.inference_mode()
def evaluate(model, dataset, limit=128, exact=False, indices=None, misses=True,
             batched=False):
    """``misses=False`` counts exact answers without generating the failed
    ones (no failures listed); ``batched`` is an NLL-only evaluation in
    padded chunks (the final train sample, informational only)."""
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
    sums = (_batched_sums(model, dataset, indices, device) if batched
            else _row_sums(model, dataset, indices, device, exact))
    for index in indices:
        if batched:
            (value, tokens), wrong, row = sums[index], None, dataset[index][2]
        else:
            value, tokens, wrong, row = sums[index]
        if not math.isfinite(value):
            raise ValueError("Nonfinite evaluation loss")
        hit = 0
        if exact:
            # Greedy generation reproduces the reference exactly when each
            # reference token is the argmax after the ones before it (as in
            # exact_hits); a miss is generated from its first wrong token on.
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


@torch.inference_mode()
def exact_hits(model, dataset, indices):
    """How many rows greedy generation answers exactly, with one pass per 32
    rows instead of one per answer byte: generation reproduces the reference
    exactly when each of its tokens is the argmax after the ones before it
    (BOS/PAD excluded as in ``generate``; rows always fit the context)."""
    model.eval()
    device = model.embedding.weight.device
    hits = 0
    for start in range(0, len(indices), 32):
        x, y = batch(dataset, indices[start : start + 32], device)
        logits = model(x).float()
        logits[..., [BOS, PAD]] = -torch.inf
        wrong = (logits.argmax(-1) != y) & (y != -100)
        hits += int((~wrong.any(1)).sum())
    return hits


class _Hashing:
    """Passes torch.save's sequential writes to ``stream`` and hashes them."""

    def __init__(self, stream):
        self.stream, self.sha = stream, hashlib.sha256()

    def write(self, data):
        self.sha.update(data)
        return self.stream.write(data)

    def flush(self):
        self.stream.flush()


def checkpoint_state(model, optimizer, step, data_sha, settings, generator):
    """What a checkpoint saves (the live tensors, not copies)."""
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
        from .lineage import model_payload

        state["schema"] = 2
        state["training_lineage"] = model_payload(model)
        del state[
            "training_history"
        ]  # Exact source hashes live in the bounded binary payload.
    return state


def write_checkpoint(directory, state, stream=None):
    """torch.save into a new fsynced temporary file in ``directory`` (CUDA
    copies on ``stream``); returns its name and sha256 (no re-read). The
    caller links it and removes the name."""
    fd, name = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as file, (
            torch.cuda.stream(stream) if stream is not None else nullcontext()
        ):
            writer = _Hashing(file)
            torch.save(state, writer)
            file.flush()
            os.fsync(file.fileno())
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return name, writer.sha.hexdigest()


def save_checkpoint(path, model, optimizer, step, data_sha, settings, generator):
    """Writes the immutable checkpoint and returns its sha256 (no re-read)."""
    name, digest = write_checkpoint(
        path.parent, checkpoint_state(model, optimizer, step, data_sha, settings, generator)
    )
    try:
        os.link(name, path)  # immutable checkpoint; never overwrite a previous one
    finally:
        Path(name).unlink(missing_ok=True)
    return digest


@contextmanager
def checkpoint_writer(directory, state, device):
    """write_checkpoint on a thread while the caller goes on; yields the
    join, which returns (name, sha256) or raises the writer's error. On
    CUDA the copies run on a side stream that waits only for the work
    queued so far. Always joined and the temporary file removed, also when
    the caller fails."""
    stream = None
    if device.type == "cuda":
        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
    pool = ThreadPoolExecutor(1)
    writing = pool.submit(write_checkpoint, directory, state, stream)
    try:
        yield writing.result
    finally:
        interrupted = None
        while True:
            try:
                pool.shutdown()  # joins the writer
                break
            except BaseException as exc:  # Ctrl+C while joining: clean up first
                interrupted = interrupted or exc
        if writing.exception() is None:
            Path(writing.result()[0]).unlink(missing_ok=True)
        if interrupted is not None:
            raise interrupted


def load_checkpoint(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["schema"] not in (1, 2):
        raise ValueError("Unknown model checkpoint")
    model = build_model(configuration(state["config"]))
    model.load_state_dict(state["model"], strict=True)
    if state["schema"] == 2:
        from .lineage import attach

        attach(model, state["training_lineage"], state["history_complete"])
        state["training_history"] = list(model.training_history)
    else:
        model.training_history, model.history_complete = validate_history(
            state.get("training_history", []), state.get("history_complete", False)
        )
    model.to(device)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite model checkpoint")
    return model, state


def train(args):
    if (
        min(args.steps, args.batch, args.accumulate, args.eval_every, args.eval_limit)
        <= 0
        or args.warmup < 0
    ):
        raise ValueError("Invalid training counts")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Invalid learning rate")
    # Execution only (not a training setting, not in checkpoints): rows per
    # forward/backward pass. The update is the same sum over the same rows,
    # normalized by the same row count, so a smaller micro-batch is the
    # "smaller steps" fallback after a memory deferral.
    microbatch = getattr(args, "microbatch", None) or args.batch
    if type(microbatch) is not int or not 1 <= microbatch <= args.batch * args.accumulate:
        raise ValueError("Invalid micro-batch")
    device = torch.device(args.device)
    cuda_blocking_sync(device)  # before this process's first CUDA context
    if getattr(args, "control_dir", None) and device.type == "cuda":
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        torch.cuda.set_per_process_memory_fraction(0.85, index)
    precision_context(device, args.precision)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    settings = {
        k: getattr(args, k)
        for k in ("batch", "accumulate", "lr", "warmup", "seed", "precision")
    }
    # New procedure fields enter the settings only when used, so older
    # checkpoints (and every other trainer) keep their exact settings.
    for name, default in (("schedule", "constant"), ("sampler", "random")):
        value = getattr(args, name, default) or default
        if value not in {"schedule": ("constant", "cosine"), "sampler": ("random", "epoch")}[name]:
            raise ValueError("Invalid training " + name)
        if value != default:
            settings[name] = value
    focus_domain = getattr(args, "focus_domain", None)
    if focus_domain is not None:
        if not isinstance(focus_domain, str) or not 1 <= len(focus_domain) <= 100:
            raise ValueError("Invalid training focus domain")
        settings["focus_domain"] = focus_domain
    data_sha = file_digest(args.data)
    state = None
    if args.resume:
        model, state = load_checkpoint(args.resume, device)
        if (
            state["optimizer"] is None
            or state["data_sha256"] != data_sha
            or state["settings"] != settings
        ):
            raise ValueError(
                "Resume requires matching dataset, optimizer and training settings"
            )
        if args.config and asdict(model.config) != json.loads(
            Path(args.config).read_text()
        ):
            raise ValueError("Resume config mismatch")
    else:
        if not args.config:
            raise ValueError("New runs require an explicit model config")
        config = configuration(json.loads(Path(args.config).read_text()))
        if args.initialize:
            model, _ = load_checkpoint(args.initialize, device)
        elif getattr(args, "initialize_bundle", None):
            from .modelbundle import load_bundle

            model, _ = load_bundle(
                args.initialize_bundle, max_parameters=config.parameters()
            )
            model.to(device)
        else:
            model = build_model(config).to(device)
            model.training_history, model.history_complete = [], True
        if model.config != config:
            raise ValueError("Initialization config mismatch")
    from .lineage import attach, extend, model_payload

    attach(model, extend(model_payload(model), args.data), model.history_complete)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    start = 0
    if state:
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        generator.set_state(state["sampler_rng"])
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] and device.type == "cuda":
            if len(state["cuda_rng"]) != torch.cuda.device_count():
                raise ValueError("CUDA device count changed; exact resume unavailable")
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    if args.steps <= start:
        raise ValueError("Target steps must exceed checkpoint step")
    training = Dataset(args.data, "train", model.config.context)
    validation = Dataset(args.data, "validation", model.config.context)
    focus_indices = focus_rows(training, focus_domain)
    weight_of = area_weights(training)
    if focus_domain and not focus_indices:
        training.close()
        validation.close()
        raise ValueError("Requested focus domain has no training examples")
    # Execution only: the same rows and tensors, gathered on the device.
    staged = (
        StagedRows(training, weight_of, device)
        if args.steps * args.batch * args.accumulate >= STAGE_EPOCHS * len(training)
        else None
    )
    # Execution options (not settings): exact answers at every evaluation on
    # a fixed balanced subset of the answerable validation rows, and one
    # evaluation of the whole train split at the end of the run.
    eval_exact, eval_indices = getattr(args, "eval_exact", False), None
    recall_indices: list[int] = []
    if eval_exact:
        from .modeldata import RECALL_TYPES, balanced_indices, reachable_types

        reachable = reachable_types(validation.db)
        eval_indices = balanced_indices(validation, args.eval_limit, reachable) or None
        # The review also counts the taught facts (they never leave train):
        # asked here too, so the best checkpoint is best by what it counts.
        recall_indices = balanced_indices(training, args.eval_limit, RECALL_TYPES)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    try:
        control = TrainingControl(
            getattr(args, "control_dir", None), gpu=device.type == "cuda"
        )
        with run_lock(output), control.signals():
            if any(p.name != "run.lock" for p in output.iterdir()):
                raise ValueError(
                    "Use a new output directory for each run/resume branch"
                )
            (output / "run.json").write_text(
                json.dumps(
                    {
                        "model": asdict(model.config),
                        "parameters": model.config.parameters(),
                        "training": settings,
                        "data_sha256": data_sha,
                        "resume": str(args.resume),
                        "initialize": str(args.initialize),
                        "initialize_bundle": str(
                            getattr(args, "initialize_bundle", None)
                        ),
                        "device": str(device),
                        "torch": str(torch.__version__),
                        "execution": {"microbatch": microbatch},
                    },
                    indent=2,
                )
                + "\n"
            )
            with (output / "metrics.jsonl").open("w") as metrics:

                def checkpoint_at(completed):
                    nonlocal saved
                    if file_digest(args.data) != data_sha:
                        raise ValueError("Dataset changed before control checkpoint")
                    path = output / f"step-{completed:09d}.pt"
                    if not path.exists():
                        save_checkpoint(
                            path,
                            model,
                            optimizer,
                            completed,
                            data_sha,
                            settings,
                            generator,
                        )
                    saved = True
                    return path.resolve()

                # Optional time-based checkpoints (no validation) so that remote
                # workers can stream progress and a takeover loses little work.
                every = getattr(args, "checkpoint_seconds", 0) or 0
                if not math.isfinite(every) or every < 0:
                    raise ValueError("Invalid checkpoint interval")
                streamed, saved = time.monotonic(), False
                for step in range(start + 1, args.steps + 1):
                    if control.boundary(
                        step - 1, lambda step=step: checkpoint_at(step - 1)
                    ):
                        return
                    if saved:  # a pause checkpoint is a resume point too: restart the timer
                        streamed, saved = time.monotonic(), False
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    # Draw all indices first; every area weighs by its rows (area_weights).
                    if settings.get("sampler") == "epoch":
                        indices = epoch_indices(
                            args.seed,
                            step,
                            len(training),
                            args.batch,
                            args.accumulate,
                            focus_indices,
                        )
                    else:
                        indices = draw_indices(
                            generator,
                            len(training),
                            args.batch,
                            args.accumulate,
                            focus_indices,
                        )
                    positions, token_count = step_tokens(
                        training, indices, args.batch, staged
                    )
                    train_loss = accumulate_gradients(
                        model, training, indices, microbatch, weight_of, device, args.precision,
                        staged,
                    )
                    norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0, error_if_nonfinite=True
                    )
                    lr = learning_rate(
                        args.lr,
                        step,
                        args.steps,
                        args.warmup,
                        settings.get("schedule", "constant"),
                    )
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    optimizer.step()
                    record = {
                        "step": step,
                        "train_nll": train_loss / token_count,
                        "gradient_norm": float(norm),
                        "lr": lr,
                        "tokens": positions,
                        "target_tokens": token_count,
                    }
                    if step % args.eval_every == 0 or step == args.steps:
                        # The step's checkpoint is written and fsynced while the
                        # evaluations run: they change no weight or optimizer state
                        # and draw no random numbers. Linked after them, as before.
                        with checkpoint_writer(
                            output,
                            checkpoint_state(
                                model, optimizer, step, data_sha, settings, generator
                            ),
                            device,
                        ) as written:
                            # Counted, not generated: nothing reads the trainer's
                            # failure texts (best() uses exact and nll).
                            record["validation"] = evaluate(
                                model,
                                validation,
                                args.eval_limit,
                                exact=eval_exact,
                                indices=eval_indices,
                                misses=False,
                            )
                            if recall_indices:
                                recall = evaluate(model, training, len(recall_indices),
                                                  exact=True, indices=recall_indices,
                                                  misses=False)
                                record["recall"] = {k: recall[k]
                                                    for k in ("exact", "examples", "nll")}
                            if step == args.steps and getattr(args, "train_eval", False):
                                # shortcut: a fixed balanced sample of the train split,
                                # enough to tell memorised from covered; the full split
                                # costs ~20 s per round on CPU already at level 0.
                                from .modeldata import balanced_indices

                                sample = balanced_indices(training, TRAIN_EVAL_LIMIT)
                                # Padded chunks of 32 rows; a graph keeps its own batch limit.
                                record["train"] = evaluate(model, training, len(sample),
                                                           indices=sample,
                                                           batched=isinstance(model, Model))
                            if file_digest(args.data) != data_sha:
                                raise ValueError(
                                    "Dataset changed during run; refusing checkpoint"
                                )
                            destination = output / f"step-{step:09d}.pt"
                            name, digest = written()
                            # immutable checkpoint; never overwrite a previous one
                            os.link(name, destination)
                        streamed = time.monotonic()
                        record["checkpoint"] = destination.name
                        record["sha256"] = digest
                    metrics.write(json.dumps(record) + "\n")
                    metrics.flush()
                    print(json.dumps(record), flush=True)
                    if every and step < args.steps and time.monotonic() - streamed >= every:
                        checkpoint_at(step)
                        streamed = time.monotonic()
                    control.status(
                        "running",
                        step,
                        str(destination.resolve()) if "checkpoint" in record else None,
                    )
                control.status("completed", args.steps, str(destination.resolve()))
    finally:
        training.close()
        validation.close()


_ALLOCATOR = re.compile(r"can't allocate memory|not enough memory|out of memory", re.I)


def memory_exhausted(error):
    """MemoryError (RLIMIT_AS, Windows job memory), torch's OutOfMemoryError
    (CUDA) or the CPU allocator's RuntimeError."""
    if isinstance(error, MemoryError):
        return True
    oom = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError
    if isinstance(error, oom):
        return True
    return isinstance(error, RuntimeError) and bool(_ALLOCATOR.search(str(error)))


def report_memory_exhausted(args, error):
    """Only a hint: the supervisor decides from the exit status and the
    cgroup. No checkpoint here: the failed update already advanced the
    sampler, so the last regular checkpoint is the consistent resume point."""
    note = f"{type(error).__name__}: {str(error)[:300]}"
    print(f"[ugin limits] memory exhausted, exit {MEMORY_EXIT_CODE}: {note}",
          file=sys.stderr, flush=True)
    for folder in (getattr(args, "output", None), getattr(args, "control_dir", None)):
        path = Path(folder) / "memory-exhausted.json" if folder else None
        if path and path.parent.is_dir() and not path.is_symlink():
            try:
                atomic_write(path, canonical({"state": "memory_exhausted", "error": note,
                                              "updated": time.time()}))
            except (OSError, ValueError):
                pass
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--context", type=int, required=True)
    p = sub.add_parser("inspect")
    p.add_argument("--config", required=True)
    p = sub.add_parser("train")
    p.add_argument("--data", required=True)
    p.add_argument("--config")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--precision", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accumulate", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--seed", type=int, default=271)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-limit", type=int, default=128)
    p.add_argument("--control-dir")
    p.add_argument("--focus-domain")
    p.add_argument("--schedule", choices=("constant", "cosine"), default="constant")
    p.add_argument("--sampler", choices=("random", "epoch"), default="random")
    p.add_argument(
        "--eval-exact",
        action="store_true",
        help="Exact answers at each evaluation on balanced answerable validation rows",
    )
    p.add_argument(
        "--train-eval",
        action="store_true",
        help="Evaluate a balanced train sample once at the last step",
    )
    p.add_argument(
        "--microbatch",
        type=int,
        help="Rows per forward/backward pass (execution only; default --batch)",
    )
    p.add_argument(
        "--checkpoint-seconds",
        type=float,
        default=0,
        help="Also save a checkpoint at most every N seconds (for streaming workers)",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resume")
    group.add_argument("--initialize")
    group.add_argument("--initialize-bundle")
    p = sub.add_parser("count-tokens")
    p.add_argument("--data", required=True)
    p.add_argument("--context", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--accumulate", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--focus-domain")
    for command in ("evaluate", "generate", "grow"):
        p = sub.add_parser(command)
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--device", default="cpu")
        if command == "evaluate":
            p.add_argument("--data", required=True)
            p.add_argument(
                "--split", choices=("validation", "sealed"), default="validation"
            )
            p.add_argument("--limit", type=int, default=128)
            p.add_argument("--output", required=True)
            p.add_argument(
                "--balanced",
                action="store_true",
                help="Answerable rows balanced by domain and family type, with strata",
            )
            p.add_argument(
                "--domain",
                help="Every row of this domain in the split (the planning mastery check)",
            )
            p.add_argument(
                "--audit",
                action="store_true",
                help="Evaluate on a foreign dataset whose families must be provably "
                "absent from the checkpoint's complete training lineage",
            )
        elif command == "generate":
            p.add_argument("--question", required=True)
            p.add_argument("--domain", default="Sprache")
            p.add_argument("--max-new", type=int, default=128)
        else:
            p.add_argument("--layers", type=int, default=0)
            p.add_argument("--context", type=int)
            p.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command in ("train", "evaluate"):
        try:
            return run_command(args)
        except Exception as error:
            if not memory_exhausted(error):
                raise
            report_memory_exhausted(args, error)
            sys.exit(MEMORY_EXIT_CODE)
    return run_command(args)


def run_command(args):
    if args.command == "prepare":
        print(json.dumps(prepare(args.source, args.output, args.context)))
    elif args.command == "inspect":
        config = configuration(json.loads(Path(args.config).read_text()))
        print(
            json.dumps(
                {
                    "config": asdict(config),
                    "parameters": config.parameters(),
                    "fp32_weights_bytes": 4 * config.parameters(),
                    "note": "Training also needs gradients, optimizer, activations and runtime memory.",
                },
                indent=2,
            )
        )
    elif args.command == "train":
        train(args)
    elif args.command == "count-tokens":
        print(json.dumps(count_tokens(args.data, args.context, args.steps, args.batch,
                                      args.accumulate, args.seed, args.focus_domain)))
    else:
        device = torch.device(args.device)
        model, state = load_checkpoint(args.checkpoint, device)
        if args.command == "generate":
            tokens = [BOS, *prompt(args.question, args.domain).encode()]
            print(
                bytes(
                    t for t in model.generate(tokens, args.max_new) if t < 256
                ).decode("utf-8", errors="replace")
            )
        elif args.command == "grow":
            grown = model.grown(args.layers, args.context)
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_checkpoint(
                path,
                grown,
                None,
                0,
                state["data_sha256"],
                {
                    "parent_sha256": file_digest(args.checkpoint),
                    "optimizer_reset": True,
                },
                torch.Generator().manual_seed(271),
            )
            print(
                json.dumps(
                    {
                        "config": asdict(grown.config),
                        "parameters": grown.config.parameters(),
                        "optimizer_reset": True,
                    }
                )
            )
        else:
            audit = getattr(args, "audit", False)
            if audit:
                from .lineage import ensure_unseen, model_payload

                data = Dataset(args.data, args.split, model.config.context)
                try:
                    families = {
                        row[0]
                        for row in data.db.execute(
                            "SELECT family FROM samples WHERE split=?", (args.split,)
                        )
                    }
                finally:
                    data.close()
                # Raises unless every audit family is absent from the exact,
                # complete ancestral family set of this checkpoint.
                ensure_unseen(model_payload(model), families)
            elif file_digest(args.data) != state["data_sha256"]:
                raise ValueError("Evaluation data differs from checkpoint dataset")
            data = Dataset(args.data, args.split, model.config.context)
            try:
                if args.balanced:
                    from .modeldata import balanced_indices, reachable_types, strata

                    reachable = reachable_types(data.db)
                    indices = balanced_indices(data, args.limit, reachable)
                    report = evaluate(model, data, args.limit, exact=True, indices=indices)
                    rows = [(data[i][2]["domain"], data[i][2]["family"], i) for i in indices]
                    failed = {f["index"] for f in report["failures"]}
                    report["strata"] = strata(rows, failed, reachable)
                elif getattr(args, "domain", None):
                    from .modeldata import domain_indices

                    indices = domain_indices(data, args.domain)
                    if not indices:
                        raise ValueError(f"No {args.domain} rows in the {args.split} split")
                    report = {"split": args.split, "domain": args.domain, "examples": len(indices),
                              "exact": exact_hits(model, data, indices)}
                else:
                    report = evaluate(model, data, args.limit, exact=True)
            finally:
                data.close()
            report.update(
                checkpoint_sha256=file_digest(args.checkpoint),
                data_sha256=state["data_sha256"],
            )
            if audit:
                report.update(audit=True, audit_data_sha256=file_digest(args.data))
            with open(args.output, "x") as stream:
                json.dump(report, stream, indent=2, ensure_ascii=False)
            print(json.dumps({k: v for k, v in report.items() if k != "failures"}))


if __name__ == "__main__":
    main()

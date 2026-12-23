"""Fixed evaluation/export tasks for the curriculum supervisor; no plug-ins."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from .common import atomic_write, canonical
from .modelbundle import export_bundle, load_bundle
from .modelcore import cuda_blocking_sync
from .modeldata import (  # noqa: F401  review_gate: re-exported for the supervisor
    RECALL_TYPES,
    Dataset,
    balanced_indices,
    domain_indices,
    file_digest,
    reachable_types,
    review_gate,
    strata,
)
from .modeltrain import batch, evaluate, exact_hits, load_checkpoint, save_checkpoint
from .modeltypes import build_model, configuration
from .verbund import PLANNING


@torch.inference_mode()
def few_shot(model, training, validation, limit=12):
    # The first train row of every domain, without reading all of them.
    examples: dict[str, dict[str, Any]] = {
        domain: training[index][2]
        for domain, index in training.db.execute(
            "SELECT domain, MIN(idx) FROM samples WHERE split=? GROUP BY domain",
            (training.split,),
        ).fetchall()
    }
    result: dict[str, Any] = {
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


def _strata(dataset, indices, evaluation, reachable=None):
    rows = [(dataset[i][2]["domain"], dataset[i][2]["family"], i) for i in indices]
    return strata(rows, {f["index"] for f in evaluation["failures"]}, reachable)


def _save(result, checkpoint, checkpoint_sha, data, data_sha, output):
    if file_digest(checkpoint) != checkpoint_sha or file_digest(data) != data_sha:
        raise ValueError("Learning artifacts changed during review")
    if Path(output).exists():
        raise FileExistsError(output)
    atomic_write(output, canonical(result))
    return result


def review(checkpoint, data, output, baseline=None, limit=48, device="cpu", nll_only=False):
    """``nll_only``: a strategy pilot's review (metastudy reads only the NLL
    gain, the per-domain NLL and the candidate's exact count), without
    failure texts, strata, recall, planning or few-shot."""
    checkpoint_sha, data_sha = file_digest(checkpoint), file_digest(data)
    if str(checkpoint).endswith(".npz"):
        # A finished bundle against another one (an expert and the newer core).
        if not baseline:
            raise ValueError("A bundle is reviewed against a baseline bundle")
        candidate, _ = load_bundle(checkpoint)
        candidate.to(device)
    else:
        candidate, state = load_checkpoint(checkpoint, device)
        if state["data_sha256"] != file_digest(data):
            raise ValueError("Curriculum candidate/data mismatch")
    if baseline:
        before, _ = load_bundle(baseline, candidate.config.parameters())
        if before.config != candidate.config:
            raise ValueError("Baseline architecture mismatch")
    else:
        torch.manual_seed(state["settings"]["seed"])
        before = build_model(configuration(state["config"]))
    before.to(device)
    dataset = Dataset(data, "validation", candidate.config.context)
    training = Dataset(data, "train", candidate.config.context)
    try:
        indices = balanced_indices(dataset, limit)
        old = evaluate(before, dataset, limit=limit, exact=True, indices=indices,
                       misses=not nll_only)
        after = evaluate(candidate, dataset, limit=limit, exact=True, indices=indices,
                         misses=not nll_only)
        if nll_only:
            return _save(
                {
                    "scope": "validation_for_learning_strategy_selection_not_final_acceptance",
                    "mode": "nll_only",
                    "candidate_sha256": checkpoint_sha,
                    "data_sha256": data_sha,
                    "baseline": old,
                    "candidate": after,
                    "nll_gain": old["nll"] - after["nll"],
                    "main_model_activated": False,
                    "evaluation_sampling": "Fixed domain/family-type strata chosen without model predictions",
                },
                checkpoint, checkpoint_sha, data, data_sha, output,
            )
        reachable = reachable_types(dataset.db)
        # Taught facts and complete tables never leave train: asked again as recall.
        recall_indices = balanced_indices(training, limit, RECALL_TYPES)
        recall, layers = {}, {}
        for name, model, evaluation in (("baseline", before, old), ("candidate", candidate, after)):
            layers[name] = {"validation": _strata(dataset, indices, evaluation, reachable)}
            if recall_indices:
                recall[name] = evaluate(
                    model, training, limit=len(recall_indices), exact=True,
                    indices=recall_indices,
                )
                layers[name]["recall"] = _strata(training, recall_indices, recall[name])
        # Planning on every held-out step (decision 18): the review's 16
        # items cannot show progress once nearly all of them are solved.
        planned = domain_indices(dataset, PLANNING)
        planning = {"examples": len(planned)} | {
            name: exact_hits(model, dataset, planned)
            for name, model in (("baseline", before), ("candidate", candidate))} if planned else None
        context_experiment = few_shot(candidate, training, dataset)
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
    return _save(result, checkpoint, checkpoint_sha, data, data_sha, output)


# Off: with the blocking sync, review and calibrate took ~4-5 % longer on the
# 950M (per-token generation waits often), so they keep the spin wait.
BLOCKING_SYNC = False

# Temperatures tried by calibrate(): below 1 sharpens, above 1 softens.
TEMPERATURES = [round(0.5 + 0.05 * step, 2) for step in range(51)]


@torch.no_grad()
def calibrate(checkpoint, data, output, device="cpu", limit=384):
    """Honest confidence: one temperature for all logits, fitted on a balanced
    sample of the validation split (never trained on) and folded into the
    final norm. Every answer stays the same; a model that is too sure of
    wrong answers (cross-entropy on few rows) stops being so."""
    model, state = load_checkpoint(checkpoint, device)
    if state["data_sha256"] != file_digest(data):
        raise ValueError("Curriculum candidate/data mismatch")
    model.eval()
    temperature = 1.0
    if hasattr(model, "norm"):  # graph models have no single output scale
        dataset = Dataset(data, "validation", model.config.context)
        try:
            pairs = []
            # The forwards and the loss only; the division of the norm weight
            # below stays under no_grad.
            with torch.inference_mode():
                for index in balanced_indices(dataset, limit):
                    item = dataset[index]
                    x, y = batch([item], [0], model.embedding.weight.device)
                    # The answer positions without a mask (no device sync): labels
                    # are -100 exactly before the answer. A fresh copy, as the
                    # mask's was, instead of a view holding the whole row's logits.
                    start = len(item[2]["prefix"]) - 1
                    pairs.append((model(x)[0, start:].float().clone(), y[0, start:]))
        finally:
            dataset.close()

        def loss(value):
            # One device sync per temperature, not one per row; the same
            # per-row sums, added as Python floats in the same order.
            sums = [torch.nn.functional.cross_entropy(logits / value, target, reduction="sum")
                    for logits, target in pairs]
            return sum(torch.stack(sums).tolist()) if sums else 0

        with torch.inference_mode():
            temperature = min(TEMPERATURES, key=lambda value: (loss(value), abs(value - 1)))
        model.norm.weight.div_(temperature)
    save_checkpoint(Path(output), model, None, state["step"], state["data_sha256"],
                    state["settings"], torch.Generator().manual_seed(271))
    return {"temperature": temperature, "checkpoint_sha256": file_digest(output)}


def main():
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 2)))
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("export")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("review")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--baseline")
    p.add_argument("--limit", type=int, default=48)
    # The plan's device: a grown model answers several times faster on the GPU.
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--nll-only", action="store_true")
    p = sub.add_parser("initialize")
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("calibrate")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p = sub.add_parser("grow")
    p.add_argument("--bundle", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    args = vars(parser.parse_args())
    operation = args.pop("command")
    if BLOCKING_SYNC:  # before this process's first CUDA context
        cuda_blocking_sync(args.get("device", "cpu"))
    if operation == "review":
        result = review(**args)
    elif operation == "calibrate":
        result = calibrate(**args)
    elif operation == "initialize":
        torch.manual_seed(271)
        model = build_model(configuration(json.loads(Path(args["config"]).read_text())))
        model.training_history = []
        model.history_complete = True
        export_bundle(model, args["output"], file_digest(args["config"]))
        result = {
            "bundle_sha256": file_digest(args["output"]),
            "initialization": "own_random_seed_271",
        }
    elif operation == "grow":
        target = configuration(json.loads(Path(args["config"]).read_text()))
        model, _ = load_bundle(args["bundle"], target.parameters())
        grown = model.widened(target.width).grown(target.layers - model.config.layers)
        if grown.config != target:
            raise ValueError("Growth only adds layers and, at the same head width, width")
        export_bundle(grown, args["output"], file_digest(args["bundle"]))
        result = {"bundle_sha256": file_digest(args["output"])}
    else:
        model, _ = load_checkpoint(args["checkpoint"], "cpu")
        export_bundle(model, args["output"], file_digest(args["checkpoint"]))
        result = {"bundle_sha256": file_digest(args["output"])}
    print(json.dumps(result))


if __name__ == "__main__":
    main()

"""Owner-started architecture experiments with train/validation/sealed separation."""

import argparse
import copy
import json
import math
import random
import sqlite3
import time
from pathlib import Path
from typing import Any

import torch

from .graphmodel import GraphModel, Limits, describe, integer, load_graph, save_graph
from .modelcore import cuda_blocking_sync
from .modeldata import Dataset, file_digest, split_for
from .modeltrain import batch as make_batch
from .modeltrain import evaluate, loss_sum


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def check_data(path, context):
    """Check family assignment without reading sealed questions or answers."""
    path = Path(path).resolve()
    if path.stat().st_size > 256 * 1024 * 1024:
        raise ValueError("Dataset exceeds architecture-lab size limit")
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute(
            "SELECT split, family, COUNT(*) FROM samples GROUP BY split, family"
        ).fetchall()
        if not rows or sum(row[2] for row in rows) > 100000:
            raise ValueError("Invalid architecture-lab dataset size")
        if any(split_for(family) != split for split, family, _ in rows):
            raise ValueError("Dataset family partition is invalid")
    for split in ("train", "validation", "sealed"):
        dataset = Dataset(path, split, context)
        try:
            if len(dataset) != sum(row[2] for row in rows if row[0] == split):
                raise ValueError("Dataset metadata count mismatch")
        finally:
            dataset.close()
    return file_digest(path)


def train_trial(
    spec,
    data,
    output,
    *,
    steps=20,
    batch=2,
    lr=0.001,
    seed=13,
    seconds=300,
    device="cpu",
    limits=Limits(),
    eval_limit=128,
):
    """Train a fresh graph; only validation determines its experimental ranking.

    No inherited weights, downloaded models, executable plug-ins or promotion.
    Bounds are enforced in-process; the caller should use OS isolation when
    running untrusted experiments. The deadline is checked between operations.
    """
    info = describe(spec, limits)
    integer(steps, 1, 100000)
    integer(batch, 1, limits.max_batch)
    integer(seed, 0, 2**31 - 1)
    integer(seconds, 1, 86400)
    integer(eval_limit, 1, 1024)
    if (
        isinstance(lr, bool)
        or not isinstance(lr, (int, float))
        or not math.isfinite(lr)
        or not 0 < lr <= 0.1
    ):
        raise ValueError("Invalid learning rate")
    if batch * info["workspace_per_sample"] > limits.max_workspace:
        raise ValueError("Training batch exceeds graph workspace limit")
    if device not in ("cpu", "cuda"):
        raise ValueError("Only explicit cpu/cuda devices are supported")
    data = Path(data).resolve()
    data_sha = check_data(data, spec["context"])
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_new(
        output / "experiment.json",
        {
            "schema": 1,
            "graph": spec,
            "data_sha256": data_sha,
            "steps": steps,
            "batch": batch,
            "lr": lr,
            "seed": seed,
            "device": device,
            "seconds": seconds,
            "eval_limit": eval_limit,
            "initialization": "own_random",
            "selection_split": "validation",
            "sealed_used_for_training_or_selection": False,
        },
    )
    start = time.monotonic()
    training = validation = None

    def deadline():
        if time.monotonic() - start >= seconds:
            raise TimeoutError("Architecture experiment exhausted its time budget")

    try:
        torch.manual_seed(seed)
        model = GraphModel(spec, limits).to(torch.device(device))
        model.execution_deadline = start + seconds
        original = output / "initial.ugraph"
        save_graph(model, original, data_sha, 0)
        training = Dataset(data, "train", spec["context"])
        validation = Dataset(data, "validation", spec["context"])
        before = evaluate(model, validation, limit=eval_limit)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        generator = torch.Generator().manual_seed(seed)
        losses = []
        for step in range(steps):
            deadline()
            model.train()
            indices = torch.randint(
                len(training), (batch,), generator=generator
            ).tolist()
            x, y = make_batch(training, indices, torch.device(device))
            optimizer.zero_grad(set_to_none=True)
            loss, tokens = loss_sum(model, x, y)
            loss = loss / tokens
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite architecture training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):
                raise ValueError("Nonfinite architecture parameters")
            if step < 4 or step == steps - 1:
                losses.append({"step": step + 1, "loss": float(loss.detach())})
        deadline()
        after = evaluate(model, validation, limit=eval_limit)
        deadline()
        if file_digest(data) != data_sha:
            raise ValueError("Training dataset changed during experiment")
        candidate = output / "candidate.ugraph"
        save_graph(model, candidate, data_sha, steps)
        report = {
            "schema": 1,
            "status": "completed",
            "steps": steps,
            "parameters": info["parameters"],
            "data_sha256": data_sha,
            "candidate_sha256": file_digest(candidate),
            "initial_sha256": file_digest(original),
            "selection_split": "validation",
            "sealed_used_for_training_or_selection": False,
            "validation_before": before,
            "validation_after": after,
            "training_observations": losses,
            "seconds": time.monotonic() - start,
            "main_model_activated": False,
        }
        write_new(output / "report.json", report)
        return report
    except Exception as exc:
        write_new(
            output / "failure.json",
            {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "main_model_activated": False,
            },
        )
        raise
    finally:
        for dataset in (training, validation):
            if dataset is not None:
                dataset.close()


def propose(context=128, width=16, count=4, seed=13, limits=Limits()):
    """Synthesize different graph topologies within the declared primitive set.

    This is seeded structural exploration, not a claim of learned invention.
    Supplied external graph specifications may contain any valid bounded DAG.
    """
    integer(count, 1, 32)
    integer(seed, 0, 2**31 - 1)
    integer(width, 2, limits.max_width // 2)
    if width % 2:
        raise ValueError("Proposal width must be even")
    rng = random.Random(seed)
    results = []
    operations = ["gru", "causal_conv", "attention", "linear"]
    rng.shuffle(operations)
    for index in range(count):
        nodes = []
        source = "input"
        for depth in range(min(1 + index // 4, max(1, (limits.max_nodes - 1) // 4))):
            op = operations[(index + depth) % len(operations)]
            name = f"branch{depth}"
            node: dict[str, Any] = {"id": name, "op": op, "inputs": [source]}
            if op in ("gru", "linear", "causal_conv"):
                node["width"] = width
            if op == "causal_conv":
                node.update(kernel=rng.choice([2, 3, 5]), dilation=rng.choice([1, 2]))
            if op == "attention":
                node["heads"] = 1
            nodes.append(node)
            activation = f"active{depth}"
            nodes.append(
                {"id": activation, "op": rng.choice(["silu", "gelu"]), "inputs": [name]}
            )
            merged = f"merge{depth}"
            if rng.randrange(2):
                nodes.extend(
                    [
                        {"id": merged, "op": "concat", "inputs": [source, activation]},
                        {
                            "id": f"project{depth}",
                            "op": "linear",
                            "inputs": [merged],
                            "width": width,
                        },
                    ]
                )
                source = f"project{depth}"
            else:
                nodes.append(
                    {"id": merged, "op": "add", "inputs": [source, activation]}
                )
                source = merged
        nodes.append({"id": "norm", "op": "rmsnorm", "inputs": [source]})
        spec = {
            "schema": 1,
            "context": context,
            "embedding": width,
            "nodes": nodes,
            "output": "norm",
        }
        describe(spec, limits)
        if spec not in results:
            results.append(spec)
    return results


def search(specs, data, output, *, seconds=300, **settings):
    """Bounded candidate comparison using validation alone; no sealed peeking."""
    if not isinstance(specs, list) or not 1 <= len(specs) <= 32:
        raise ValueError("Search requires 1..32 graph candidates")
    specs = copy.deepcopy(specs)
    for spec in specs:
        describe(spec, settings.get("limits", Limits()))
    integer(seconds, 1, 86400)
    if settings.get("device") == "cuda":  # before this process's first CUDA context
        cuda_blocking_sync("cuda")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / "search-plan.json", {"graphs": specs, "seconds": seconds})
    started = time.monotonic()
    results = []
    for index, spec in enumerate(specs):
        remaining = math.floor(seconds - (time.monotonic() - started))
        if remaining < 1:
            break
        if (output / "STOP").exists():
            break
        try:
            report = train_trial(
                spec, data, output / f"trial-{index:03d}", seconds=remaining, **settings
            )
            results.append(
                {
                    "trial": f"trial-{index:03d}",
                    "status": "completed",
                    "validation_nll": report["validation_after"]["nll"],
                    "parameters": report["parameters"],
                    "candidate_sha256": report["candidate_sha256"],
                }
            )
        except (ValueError, TimeoutError, RuntimeError) as exc:
            results.append(
                {"trial": f"trial-{index:03d}", "status": "failed", "error": str(exc)}
            )
    valid = [row for row in results if row["status"] == "completed"]
    selected = (
        min(valid, key=lambda row: (row["validation_nll"], row["parameters"]))
        if valid
        else None
    )
    report = {
        "schema": 1,
        "trials": results,
        "selected": selected,
        "selection_split": "validation",
        "sealed_used_for_selection": False,
        "independent_review_required": True,
        "main_model_activated": False,
        "stopped": (output / "STOP").exists(),
        "seconds": time.monotonic() - started,
    }
    write_new(output / "search-report.json", report)
    return report


def independent_review(
    trial, data, output, *, limits=Limits(), eval_limit=128, seconds=300
):
    """Separate fixed evaluator; candidates cannot supply their scoring function.

    Reads sealed data only after a trial was completed. The verdict compares the
    trained graph to its own random initialization, not to UGIN's main model.
    A passing lab result grants no installation, training or network authority.
    """
    integer(eval_limit, 12, 1024)
    integer(seconds, 1, 86400)
    deadline = time.monotonic() + seconds
    trial = Path(trial).resolve()
    report = json.loads((trial / "report.json").read_text())
    if report.get("status") != "completed":
        raise ValueError("Only completed graph experiments can be reviewed")
    candidates = []
    for name, field in (
        ("candidate.ugraph", "candidate_sha256"),
        ("initial.ugraph", "initial_sha256"),
    ):
        path = trial / name
        if (
            path.is_symlink()
            or path.resolve().parent != trial
            or file_digest(path) != report[field]
        ):
            raise ValueError("Graph artifact does not match completed experiment")
        candidates.append(load_graph(path, limits))
    (model, metadata), (baseline, original) = candidates
    model.execution_deadline = baseline.execution_deadline = deadline
    if (
        metadata["graph"] != original["graph"]
        or original["steps"] != 0
        or metadata["steps"] != report["steps"]
        or metadata["data_sha256"] != original["data_sha256"]
        or metadata["data_sha256"] != report["data_sha256"]
        or check_data(data, model.spec["context"]) != metadata["data_sha256"]
    ):
        raise ValueError("Evaluation data or graph provenance mismatch")
    dataset = Dataset(data, "sealed", model.spec["context"])
    try:
        before = evaluate(baseline, dataset, limit=eval_limit, exact=True)
        after = evaluate(model, dataset, limit=eval_limit, exact=True)
        count = min(eval_limit, len(dataset))
        families = {
            dataset[i * len(dataset) // count][2]["family"] for i in range(count)
        }
    finally:
        dataset.close()
    enough = after["examples"] >= 12 and len(families) >= 4
    domain_no_regression = all(
        values["nll"] <= before["domains"][domain]["nll"] * 1.02
        for domain, values in after["domains"].items()
    )
    passed = bool(
        enough
        and domain_no_regression
        and after["nll"] <= before["nll"] * 0.99
        and after["exact"] >= before["exact"]
    )
    result = {
        "schema": 1,
        "scope": "lab_graph_against_own_random_initialization",
        "candidate_sha256": report["candidate_sha256"],
        "data_sha256": metadata["data_sha256"],
        "split": "sealed",
        "evaluated_families": len(families),
        "baseline": before,
        "candidate": after,
        "passed_lab_gate": passed,
        "sufficient_coverage": enough,
        "per_domain_no_regression": domain_no_regression,
        "gate": {
            "minimum_examples": 12,
            "minimum_families": 4,
            "nll_improvement": 0.01,
            "max_per_domain_nll_regression": 0.02,
            "exact_regression_allowed": False,
        },
        "main_model_activated": False,
        "warning": "Repeated use of this sealed set invalidates its role as an unseen final test.",
    }
    if file_digest(data) != metadata["data_sha256"]:
        raise ValueError("Evaluation dataset changed during review")
    write_new(output, result)
    return result


def export_main(trial, output, limits=Limits()):
    """Export a lab candidate to the common trainer; no registry activation."""
    from .modelbundle import export_bundle

    trial = Path(trial).resolve()
    report = json.loads((trial / "report.json").read_text())
    path = trial / "candidate.ugraph"
    if (
        path.is_symlink()
        or report["status"] != "completed"
        or file_digest(path) != report["candidate_sha256"]
    ):
        raise ValueError("Graph candidate differs from completed experiment")
    model, metadata = load_graph(path, limits)
    if (
        metadata["steps"] != report["steps"]
        or metadata["data_sha256"] != report["data_sha256"]
    ):
        raise ValueError("Graph training provenance mismatch")
    model.training_history = [metadata["data_sha256"]]
    model.history_complete = True
    export_bundle(model, output, file_digest(path), limits.max_parameters)
    return {
        "bundle_sha256": file_digest(output),
        "config": {
            "kind": "graph",
            "context": model.spec["context"],
            "spec": model.spec,
        },
        "requires_main_registry_assessment": True,
        "main_model_activated": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    proposal = sub.add_parser("propose")
    proposal.add_argument("--output", required=True)
    proposal.add_argument("--context", type=int, default=128)
    proposal.add_argument("--width", type=int, default=16)
    proposal.add_argument("--count", type=int, default=4)
    proposal.add_argument("--seed", type=int, default=13)
    for command in ("train", "search"):
        item = sub.add_parser(command)
        item.add_argument(
            "--spec", required=True, help="One graph, or a list for search"
        )
        item.add_argument("--data", required=True)
        item.add_argument("--output", required=True)
        item.add_argument("--steps", type=int, default=20)
        item.add_argument("--batch", type=int, default=2)
        item.add_argument("--lr", type=float, default=0.001)
        item.add_argument("--seed", type=int, default=13)
        item.add_argument("--seconds", type=int, default=300)
        item.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    review = sub.add_parser("review")
    review.add_argument("--trial", required=True)
    review.add_argument("--data", required=True)
    review.add_argument("--output", required=True)
    review.add_argument("--eval-limit", type=int, default=128)
    review.add_argument("--seconds", type=int, default=300)
    export = sub.add_parser("export")
    export.add_argument("--trial", required=True)
    export.add_argument("--output", required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "propose":
        output = args.pop("output")
        result = propose(**args)
        write_new(output, result)
        print(json.dumps({"generated_graphs": len(result), "output": output}))
    elif command == "review":
        print(json.dumps(independent_review(**args), ensure_ascii=False))
    elif command == "export":
        print(json.dumps(export_main(**args), ensure_ascii=False))
    else:
        spec = Path(args.pop("spec"))
        if spec.stat().st_size > 1024 * 1024:
            raise ValueError("Graph specification is too large")
        value = json.loads(spec.read_text())
        function = train_trial if command == "train" else search
        print(json.dumps(function(value, **args), ensure_ascii=False))


if __name__ == "__main__":
    main()

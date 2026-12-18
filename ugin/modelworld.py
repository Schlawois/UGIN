"""Owner-operated bridge from protected toy worlds to scalable model training.

Reference solvers create labelled examples; evaluation executes only toy actions.
No host tools, network, automatic activation or changes to protected rules.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from . import switches, worlds
from .modeldata import file_digest, prompt, split_for


def example(kind, size, seed):
    if kind == "maze":
        world = worlds.generate(size, seed, task=7)
        question = worlds.describe(world, (0, 0, 0))
        answer = "".join(worlds.solve(world))
    elif kind == "switch":
        world = switches.generate(size, seed)
        question = switches.describe(world, 0)
        answer = switches.solve(world)
    else:
        raise ValueError("Unknown toy world")
    row = dict(
        domain="Weltplanung",
        question=question,
        answer=answer,
        family=world.family,
        provenance=f"UGIN reference solver; {kind}; seed={seed}",
        license="Locally generated synthetic examples",
    )
    return world, row


def generate(destination, kind, size, count, seed=0):
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("World count must be between 1 and 10000")
    if type(seed) is not int or not 0 <= seed < 2**63 - count * 100:
        raise ValueError("Invalid seed range")
    # Prepare everything before publishing; failed requests never leave half a corpus.
    rows, seen = [], set()
    for offset in range(count * 100):
        world, row = example(kind, size, seed + offset)
        if world.family in seen:
            continue
        seen.add(world.family)
        rows.append(row)
        if len(rows) == count:
            break
    if len(rows) != count:
        raise ValueError("Not enough distinct families at this size; enlarge the world")
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    with Path(destination).open("x", encoding="utf-8") as stream:
        stream.write(text)
    return {
        "examples": len(rows),
        "splits": {
            s: sum(split_for(r["family"]) == s for r in rows)
            for s in ("train", "validation", "sealed")
        },
        "required_context": max(
            len((prompt(r["question"], r["domain"]) + r["answer"]).encode()) + 1
            for r in rows
        ),
    }


def execute(kind, world, actions, max_steps=512):
    if not isinstance(actions, str) or len(actions) > max_steps:
        return False
    # Strict alphabet, no stripping explanations or evaluating code.
    alphabet = worlds.ACTIONS if kind == "maze" else "01234567"[: world.size]
    if any(action not in alphabet for action in actions):
        return False
    state = (0, 0, 0) if kind == "maze" else 0
    for action in actions:
        state = (
            worlds.step(world, state, action)
            if kind == "maze"
            else switches.step(world, state, action)
        )
    return worlds.success(world, state) if kind == "maze" else state == world.goal


def evaluate(
    model,
    kind,
    size,
    count,
    seed,
    split="validation",
    max_steps=128,
    excluded_families=(),
):
    if (
        split not in ("validation", "sealed")
        or not 1 <= count <= 256
        or not 1 <= max_steps <= 512
    ):
        raise ValueError("Invalid evaluation budget")
    if type(seed) is not int or not 0 <= seed < 2**63 - count * 200:
        raise ValueError("Invalid evaluation seed")
    seen, excluded = set(), set(excluded_families)
    records = []
    for offset in range(count * 200):
        world, row = example(kind, size, seed + offset)
        if (
            split_for(world.family) != split
            or world.family in seen
            or world.family in excluded
        ):
            continue
        seen.add(world.family)
        if len(row["answer"]) > max_steps:
            continue
        tokens = [256, *prompt(row["question"], row["domain"]).encode()]
        if len(tokens) > model.config.context:
            raise ValueError(
                "World exceeds model context; evaluation must not truncate"
            )
        generated = model.generate(tokens, max_steps + 1)
        ended = bool(generated and generated[-1] == 257)
        valid_bytes = all(0 <= t < 256 for t in generated[:-1]) if ended else False
        answer = bytes(t for t in generated if 0 <= t < 256).decode(
            "utf-8", errors="replace"
        )
        solved = ended and valid_bytes and execute(kind, world, answer, max_steps)
        records.append(
            {
                "family": world.family,
                "world": asdict(world),
                "question": row["question"],
                "reference": row["answer"],
                "generated": answer,
                "solved": solved,
            }
        )
        if len(records) == count:
            break
    if len(records) != count:
        raise ValueError("Insufficient independent world families within search budget")
    return {
        "kind": kind,
        "size": size,
        "split": split,
        "examples": count,
        "solved": sum(r["solved"] for r in records),
        "records": records,
        "note": "Toy-world execution score, not an automatic promotion decision",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--kind", choices=("maze", "switch"), required=True)
        p.add_argument("--size", type=int, required=True)
        p.add_argument("--count", type=int, default=60)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--output", required=True)
        if name == "evaluate":
            p.add_argument("--checkpoint", required=True)
            p.add_argument("--training-data", action="append", required=True)
            p.add_argument(
                "--split", choices=("validation", "sealed"), default="validation"
            )
            p.add_argument("--max-steps", type=int, default=128)
    args = parser.parse_args()
    if args.command == "generate":
        result = generate(args.output, args.kind, args.size, args.count, args.seed)
    else:
        import torch

        from .modeldata import Dataset
        from .modeltrain import load_checkpoint

        torch.set_num_threads(1)
        model, _ = load_checkpoint(args.checkpoint, torch.device("cpu"))
        if not model.history_complete or set(model.training_history) != {
            file_digest(p) for p in args.training_data
        }:
            raise ValueError(
                "All ancestral training datasets are required for independent evaluation"
            )
        excluded: set[str] = set()
        for path in args.training_data:
            data = Dataset(path, "train", model.config.context)
            try:
                excluded.update(
                    row[0]
                    for row in data.db.execute("SELECT DISTINCT family FROM samples")
                )
            finally:
                data.close()
        result = evaluate(
            model.eval(),
            args.kind,
            args.size,
            args.count,
            args.seed,
            args.split,
            args.max_steps,
            excluded,
        )
        result["checkpoint_sha256"] = file_digest(args.checkpoint)
        with Path(args.output).open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "records"}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()

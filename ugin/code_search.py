"""Bounded program synthesis from disclosed training examples, never final labels.

This is a small symbolic search, not a claim of neural or unrestricted invention.
Every executable candidate and baseline runs in the existing OS sandbox. Selecting
a proposal grants no permission; ResearchLab, codecompare and USD remain separate.
"""

import argparse
import ast
import copy
import hashlib
import json
import statistics
import time

from .codecompare import _timing, _trial, reference_suite, source_file
from .common import atomic_write
from .research_goals import GoalPolicy
from .researchlab import ResearchLab, encoded, private_location, read_json

ORIGIN = "bounded_program_synthesis"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    atomic_write(path, encoded(value))


def grammar():
    """Generate syntax trees from a closed, fixed-cost grammar, not task labels."""
    groups: dict[str, list[ast.expr]] = {}
    for family, names in (
        ("numeric_reduction", ("sum", "len", "min", "max")),
        ("ordering", ("sorted",)),
        ("boolean_reduction", ("all", "any")),
    ):
        groups[family] = [
            ast.Call(
                func=ast.Name(id=name, ctx=ast.Load()),
                args=[ast.Name(id="x", ctx=ast.Load())],
                keywords=[],
            )
            for name in names
        ]
    groups["pair_arithmetic"] = [
        ast.BinOp(
            left=ast.Subscript(
                value=ast.Name(id="x", ctx=ast.Load()),
                slice=ast.Constant(value=0),
                ctx=ast.Load(),
            ),
            op=operation(),
            right=ast.Subscript(
                value=ast.Name(id="x", ctx=ast.Load()),
                slice=ast.Constant(value=1),
                ctx=ast.Load(),
            ),
        )
        for operation in (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)
    ]
    return groups


def source(expression):
    if sum(1 for _ in ast.walk(expression)) > 32:
        raise ValueError("Generated expression exceeds fixed grammar budget")
    tree = ast.parse("def solve(x):\n    return None\n")
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    statement = function.body[0]
    assert isinstance(statement, ast.Return)
    statement.value = copy.deepcopy(expression)
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def verifier(expression):
    tree = ast.parse(
        "def verify(x, answer):\n"
        "    result = None\n"
        "    return type(answer) is type(result) and answer == result\n"
    )
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    statement = function.body[0]
    assert isinstance(statement, ast.Assign)
    statement.value = copy.deepcopy(expression)
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def analyze(source_text):
    tree = ast.parse(source_text)
    nodes = list(ast.walk(tree))
    if len(nodes) > 1500:
        raise ValueError("Baseline AST exceeds analysis budget")
    loops = sum(isinstance(n, (ast.For, ast.While)) for n in nodes)
    operators = sorted(
        {
            type(n.op).__name__
            for n in nodes
            if isinstance(n, (ast.BinOp, ast.AugAssign))
        }
    )
    calls = sorted(
        {
            n.func.id
            for n in nodes
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
    )
    hypotheses = [
        "A bounded built-in reduction, ordering operation or pair expression may match the disclosed examples."
    ]
    if loops:
        hypotheses.append(
            "The baseline contains a loop; a matching expression may remove repeated Python iteration. Measurements must decide."
        )
    return {
        "nodes": len(nodes),
        "loops": loops,
        "operators": operators,
        "calls": calls[:40],
        "imports": sum(isinstance(n, (ast.Import, ast.ImportFrom)) for n in nodes),
        "hypotheses": hypotheses,
        "semantic_equivalence_proved": False,
    }


def inspect(root):
    root = private_location(root)
    report, _ = read_json(root / "report.json", 240000)
    if report.get("origin") != ORIGIN or report.get("schema") != 1:
        raise ValueError("Unknown synthesis report")
    for name, key in (
        ("baseline.py", "baseline_sha256"),
        ("training.json", "training_snapshot_sha256"),
    ):
        path = root / name
        if path.is_symlink() or digest(path.read_bytes()) != report[key]:
            raise ValueError("Synthesis input evidence changed")
    for row in report["candidates"]:
        name = row["file"]
        if name != "candidate-" + str(row["index"]) + ".py":
            raise ValueError("Invalid candidate evidence name")
        path = root / name
        if path.is_symlink() or digest(path.read_bytes()) != row["source_sha256"]:
            raise ValueError("Synthesized source evidence changed")
    if report.get("selection_sha256"):
        selected, sha = read_json(root / "selection.json", 240000)
        if (
            sha != report["selection_sha256"]
            or selected["candidates"] != report["candidates"]
        ):
            raise ValueError("Synthesis selection evidence changed")
        for key in ("selected", "baseline_sha256", "training_snapshot_sha256"):
            if selected[key] != report[key]:
                raise ValueError("Synthesis selection binding changed")
    return report


def search(
    baseline,
    training,
    output,
    research_root,
    *,
    max_candidates=16,
    repetitions=3,
    seconds=90,
    prior=None,
):
    """Search training examples, freeze a winner, and submit an unverified proposal.

    There is deliberately no final-reference argument. Failed or incomplete trials
    remain in the report. A fresh output directory is required for every search.
    """
    if type(max_candidates) is not int or not 1 <= max_candidates <= 24:
        raise ValueError("Candidate budget must be 1..24")
    if type(repetitions) is not int or repetitions not in (3, 5, 7):
        raise ValueError("Repetitions must be 3, 5 or 7")
    if type(seconds) is not int or not 5 <= seconds <= 120:
        raise ValueError("Search deadline must be 5..120 seconds")
    baseline = private_location(baseline)
    training = private_location(training)
    baseline_source, baseline_sha = source_file(baseline)
    examples, training_sha = read_json(training, 60000)
    reference_suite(examples)
    inputs = [case["input"] for case in examples["cases"]]
    expected = [case["expected"] for case in examples["cases"]]
    if any(not isinstance(item, list) or not 1 <= len(item) <= 32 for item in inputs):
        raise ValueError("This grammar requires bounded nonempty list inputs")
    analysis = analyze(baseline_source)
    groups = grammar()
    history = inspect(prior) if prior else None
    policy = GoalPolicy(list(groups))
    if history:
        for row in history["candidates"]:
            if row["family"] not in groups:
                raise ValueError("Unknown prior grammar family")
            policy.observe(row["family"], row["correct_cases"], history["cases"])
    root = private_location(output)
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    atomic_write(root / "baseline.py", baseline_source.encode(), mode=0o400)
    atomic_write(root / "training.json", encoded(examples), mode=0o400)
    report = {
        "schema": 1,
        "origin": ORIGIN,
        "status": "searching",
        "baseline_sha256": baseline_sha,
        "training_sha256": training_sha,
        "training_snapshot_sha256": digest(encoded(examples)),
        "training_provenance": examples["provenance"],
        "cases": len(inputs),
        "baseline_analysis": analysis,
        "budgets": {
            "max_candidates": max_candidates,
            "repetitions": repetitions,
            "seconds": seconds,
        },
        "prior_selection_sha256": history.get("selection_sha256") if history else None,
        "allocation": "GoalPolicy uses actual observed training correctness per grammar family; all remaining expressions stay eligible.",
        "baseline_trials": [],
        "candidates": [],
        "selected": None,
        "proposal_id": None,
        "final_reference_read": False,
        "permissions_changed": False,
        "code_applied": False,
        "claim_scope": "Bounded symbolic synthesis on disclosed training examples. The verifier shares the selected expression and is not independent proof. Final reference and USD validation are still required.",
    }
    write(root / "report.json", report)
    deadline = time.monotonic() + seconds

    def trial(candidate):
        if time.monotonic() >= deadline:
            raise TimeoutError("Synthesis search deadline exhausted")
        answers, elapsed = _trial(candidate, inputs, 1)
        failed = [
            i
            for i, (value, target) in enumerate(zip(answers[0], expected))
            if encoded(value) != encoded(target)
        ]
        return {
            "elapsed_seconds": elapsed,
            "failed_cases": failed,
            "answer_sha256": digest(encoded(answers)),
        }

    try:
        for _ in range(repetitions):
            result = trial(baseline_source)
            report["baseline_trials"].append(result)
            write(root / "report.json", report)
            if result["failed_cases"]:
                report["status"] = "baseline_rejected"
                write(root / "report.json", report)
                return report
        while any(groups.values()) and len(report["candidates"]) < max_candidates:
            if time.monotonic() >= deadline:
                report["budget_exhausted"] = True
                break
            # Exhausted families leave the allocator; their measured observations
            # stay in the report and in the other families' history.
            policy.history = {
                name: values for name, values in policy.history.items() if groups[name]
            }
            family = policy.choose()
            expression = groups[family].pop(0)
            text = source(expression)
            index = len(report["candidates"])
            row = {
                "index": index,
                "family": family,
                "expression": ast.unparse(expression),
                "file": "candidate-" + str(index) + ".py",
                "source_sha256": digest(text.encode()),
                "trials": [],
                "correct_cases": 0,
                "status": "evaluating",
            }
            atomic_write(root / row["file"], text.encode(), mode=0o400)
            report["candidates"].append(row)
            write(root / "report.json", report)
            try:
                for _ in range(repetitions):
                    result = trial(text)
                    row["trials"].append(result)
                    row["correct_cases"] = min(
                        len(inputs) - len(t["failed_cases"]) for t in row["trials"]
                    )
                    write(root / "report.json", report)
                    if result["failed_cases"]:
                        row["status"] = "incorrect"
                        break
                else:
                    row["status"] = "training_correct"
                    row["median_seconds"] = statistics.median(
                        t["elapsed_seconds"] for t in row["trials"]
                    )
            except Exception as exc:
                row["status"] = "execution_failed"
                row["error"] = type(exc).__name__ + ": " + str(exc)[:1600]
            policy.observe(family, row["correct_cases"], len(inputs))
            write(root / "report.json", report)
        eligible = [
            row for row in report["candidates"] if row["status"] == "training_correct"
        ]
        if not eligible:
            report["status"] = "no_correct_candidate"
            write(root / "report.json", report)
            return report
        selected = min(
            eligible, key=lambda row: (row["median_seconds"], row["source_sha256"])
        )
        report["selected"] = {
            key: selected[key]
            for key in (
                "index",
                "file",
                "source_sha256",
                "family",
                "expression",
                "median_seconds",
            )
        }
        report["training_timing"] = _timing(
            [t["elapsed_seconds"] for t in report["baseline_trials"]],
            [t["elapsed_seconds"] for t in selected["trials"]],
            selected["source_sha256"] != baseline_sha,
        )
        if (
            source_file(baseline)[1] != baseline_sha
            or read_json(training, 60000)[1] != training_sha
        ):
            raise ValueError("Search inputs changed during measurement")
        report["status"] = "selected_training_correct"
        write(root / "selection.json", report)
        report["selection_sha256"] = digest((root / "selection.json").read_bytes())
        expression = ast.parse(selected["expression"], mode="eval").body
        selected_source = (root / selected["file"]).read_text()
        if digest(selected_source.encode()) != selected["source_sha256"]:
            raise ValueError("Selected source changed before submission")
        proposal = {
            "field": "Bounded synthesis: " + selected["family"],
            "hypothesis": "Generated expression "
            + selected["expression"]
            + " matches all "
            + str(len(inputs))
            + " disclosed training examples. It may replace the analyzed baseline; unseen correctness and speed remain to be independently tested.",
            "solver": selected_source,
            "verifier": verifier(expression),
        }
        report["proposal_id"] = ResearchLab(research_root).submit(
            proposal,
            {
                "kind": ORIGIN,
                "selection_sha256": report["selection_sha256"],
                "source_sha256": selected["source_sha256"],
                "baseline_sha256": baseline_sha,
                "training_sha256": training_sha,
                "final_reference_used": False,
            },
        )
    except Exception as exc:
        report["status"] = "execution_failed"
        report["error"] = type(exc).__name__ + ": " + str(exc)[:1600]
    write(root / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "training", "output", "research-root"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--max-candidates", type=int, default=16)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seconds", type=int, default=90)
    parser.add_argument("--prior")
    print(json.dumps(search(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()

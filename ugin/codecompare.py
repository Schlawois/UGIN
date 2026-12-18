"""Compare pure Python solvers against an owner's hidden external reference.

Candidate timing is measured by the parent, including OS sandbox startup.
A passing report grants no permission and never installs or replaces code.
"""

import argparse
import ast
import hashlib
import json
import math
import statistics
import tempfile
import time
from pathlib import Path

from .common import atomic_write
from .processsandbox import sandbox_python
from .researchlab import encoded, private_location, read_json


def source_file(path):
    path = private_location(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 8000:
        raise ValueError("Expected a regular Python source of 1..8000 bytes")
    data = path.read_bytes()
    if len(data) > 8000:
        raise ValueError("Source grew beyond budget")
    source = data.decode("utf-8")
    tree = ast.parse(source)
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "solve"
    ]
    if len(functions) != 1:
        raise ValueError("Source must define one solve(input) function")
    args = functions[0].args
    if (
        len(args.posonlyargs) + len(args.args) != 1
        or args.vararg
        or args.kwarg
        or args.kwonlyargs
        or args.defaults
    ):
        raise ValueError("Source must define solve(input) without optional arguments")
    return source, hashlib.sha256(data).hexdigest()


def reference_suite(value):
    if not isinstance(value, dict) or set(value) != {"provenance", "cases"}:
        raise ValueError("Reference requires provenance and cases")
    if (
        not isinstance(value["provenance"], str)
        or not 1 <= len(value["provenance"]) <= 1000
    ):
        raise ValueError("Reference provenance required")
    cases = value["cases"]
    if not isinstance(cases, list) or not 6 <= len(cases) <= 32:
        raise ValueError("Reference requires 6..32 cases")
    inputs, families = set(), set()
    for case in cases:
        if not isinstance(case, dict) or set(case) not in (
            {"family", "input", "expected"},
            {"family", "input", "expected", "wrong"},
        ):
            raise ValueError("Invalid reference case")
        if not isinstance(case["family"], str) or not 1 <= len(case["family"]) <= 100:
            raise ValueError("Reference family required")
        families.add(case["family"])
        item = encoded(case["input"])
        if item in inputs:
            raise ValueError("Duplicate reference input")
        inputs.add(item)
        if len(item) > 512 or len(encoded(case["expected"])) > 512:
            raise ValueError("Reference value exceeds budget")
    if len(families) < 3:
        raise ValueError("Reference requires at least three families")
    return value


def _script(source, inputs, iterations):
    script = (
        source
        + "\nimport json as _ugin_json\n"
        + "_ugin_results = []\n"
        + f"for _ugin_iteration in range({iterations}):\n"
        + "    _ugin_results.append([solve(_ugin_item) for _ugin_item in "
        + "_ugin_json.loads("
        + repr(encoded(inputs).decode())
        + ")])\n"
        + "print(_ugin_json.dumps(_ugin_results, allow_nan=False))\n"
    )
    if len(script.encode()) > 25000:
        raise ValueError("Source and inputs exceed sandbox source budget")
    return script


def _trial(source, inputs, iterations):
    script = _script(source, inputs, iterations)
    with tempfile.TemporaryDirectory(prefix="ugin-codecompare-empty-") as empty:
        started = time.perf_counter()
        result = sandbox_python(script, allowed=True, package_directory=Path(empty))
        elapsed = time.perf_counter() - started
    if result["returncode"] != 0:
        raise ValueError("Solver failed inside sandbox: " + result["stderr"][:1000])
    answers = json.loads(result["stdout"])
    if (
        not isinstance(answers, list)
        or len(answers) != iterations
        or any(not isinstance(row, list) or len(row) != len(inputs) for row in answers)
    ):
        raise ValueError("Solver returned an invalid answer count")
    encoded(answers)
    if len(encoded(answers)) > 48000:
        raise ValueError("Solver answers exceed output budget")
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid external duration measurement")
    return answers, elapsed


def _timing(baseline, candidate, different_sources):
    before, after = statistics.median(baseline), statistics.median(candidate)
    ratio = before / after
    observed = different_sources and ratio >= 1.10 and min(baseline) > max(candidate)
    return {
        "baseline_median_seconds": before,
        "candidate_median_seconds": after,
        "median_speed_ratio": ratio,
        "speed_gain_observed": observed,
        "criterion": "Different source, baseline/candidate median >= 1.10, and every candidate trial faster than every baseline trial.",
        "scope": "End-to-end isolated execution including sandbox startup on this host; no statistical or general speed guarantee.",
    }


def compare(baseline, candidate, suite, output, repetitions=3, iterations=1):
    if type(repetitions) is not int or repetitions not in (3, 5, 7, 9):
        raise ValueError("Repetitions must be 3, 5, 7 or 9")
    if type(iterations) is not int or not 1 <= iterations <= 32:
        raise ValueError("Iterations must be 1..32")
    baseline, candidate, suite = (
        private_location(path) for path in (baseline, candidate, suite)
    )
    sources, digests = {}, {}
    for kind, path in (("baseline", baseline), ("candidate", candidate)):
        sources[kind], digests[kind] = source_file(path)
    reference, suite_sha = read_json(suite, 60000)
    reference_suite(reference)
    inputs = [case["input"] for case in reference["cases"]]
    expected = [case["expected"] for case in reference["cases"]]
    if len(encoded([expected] * iterations)) > 48000:
        raise ValueError("Requested repeated outputs exceed budget")
    for source in sources.values():
        _script(source, inputs, iterations)
    root = private_location(output)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    for kind, source in sources.items():
        atomic_write(root / f"{kind}.py", source.encode(), mode=0o400)
    atomic_write(root / "reference.json", encoded(reference), mode=0o400)
    report = {
        "schema": 1,
        "baseline_sha256": digests["baseline"],
        "candidate_sha256": digests["candidate"],
        "reference_sha256": suite_sha,
        "reference_snapshot_sha256": hashlib.sha256(encoded(reference)).hexdigest(),
        "reference_provenance": reference["provenance"],
        "cases": len(inputs),
        "families": len({case["family"] for case in reference["cases"]}),
        "repetitions": repetitions,
        "iterations_per_trial": iterations,
        "trials": [],
        "status": "execution_failed",
        "correctness_passed": False,
        "speed_gain_observed": False,
        "passed": False,
        "permissions_changed": False,
        "code_applied": False,
        "claim_scope": "Only these externally supplied cases and these measurements. Label truth and independence require owner review.",
    }
    times: dict[str, list[float]] = {"baseline": [], "candidate": []}
    correct = {"baseline": True, "candidate": True}
    try:
        for repeat in range(repetitions):
            order = (
                ("baseline", "candidate")
                if repeat % 2 == 0
                else ("candidate", "baseline")
            )
            for kind in order:
                answers, elapsed = _trial(sources[kind], inputs, iterations)
                failed = sorted(
                    {
                        index
                        for row in answers
                        for index, (answer, target) in enumerate(zip(row, expected))
                        if encoded(answer) != encoded(target)
                    }
                )
                correct[kind] = correct[kind] and not failed
                times[kind].append(elapsed)
                report["trials"].append(
                    {
                        "source": kind,
                        "repetition": repeat,
                        "elapsed_seconds": elapsed,
                        "failed_cases": failed,
                        "answer_sha256": hashlib.sha256(encoded(answers)).hexdigest(),
                    }
                )
                # An invalid reference or candidate never earns speed credit.
                if failed:
                    report["status"] = (
                        "reference_rejected"
                        if kind == "baseline"
                        else "candidate_rejected"
                    )
                    atomic_write(root / "report.json", encoded(report))
                    return report
        for kind, path in (("baseline", baseline), ("candidate", candidate)):
            if source_file(path)[1] != digests[kind]:
                raise ValueError("Source changed during comparison")
        if read_json(suite, 60000)[1] != suite_sha:
            raise ValueError("Reference changed during comparison")
        timing = _timing(
            times["baseline"],
            times["candidate"],
            digests["baseline"] != digests["candidate"],
        )
        report.update(timing)
        report["correctness_passed"] = all(correct.values())
        report["passed"] = (
            report["correctness_passed"] and timing["speed_gain_observed"]
        )
        report["status"] = (
            "measured_gain" if report["passed"] else "correct_without_measured_gain"
        )
    except Exception as exc:
        report["error"] = type(exc).__name__ + ": " + str(exc)[:1600]
    atomic_write(root / "report.json", encoded(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "suite", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=1)
    result = compare(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

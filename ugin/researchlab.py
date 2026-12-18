"""Owner-started open research proposals with separately scored reference tests.

Proposed solvers and verifiers run only inside the existing OS sandbox. Passing
a reference suite establishes a bounded observation, never a new permission or
a universal scientific claim.
"""

import argparse
import ast
import hashlib
import json
import secrets
import tempfile
from pathlib import Path
from typing import Any

from .common import atomic_write
from .processsandbox import sandbox_python


def encoded(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, allow_nan=False
    ).encode()


def read_json(path, maximum):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > maximum:
        raise ValueError("Expected a bounded regular JSON file")
    data = path.read_bytes()
    if len(data) > maximum:
        raise ValueError("File grew beyond its budget")
    value = json.loads(data)
    encoded(value)  # Reject NaN/infinity, including nested values.
    return value, hashlib.sha256(data).hexdigest()


def private_location(path):
    resolved = Path(path).resolve()
    if any(
        resolved.is_relative_to(Path(root).resolve())
        for root in ("/usr", "/lib", "/lib64")
    ):
        raise ValueError(
            "Research references must be outside the sandbox runtime mounts"
        )
    return resolved


def validate_proposal(value):
    if not isinstance(value, dict) or set(value) != {
        "field",
        "hypothesis",
        "solver",
        "verifier",
    }:
        raise ValueError("Proposal needs field, hypothesis, solver and verifier")
    for name, maximum in (
        ("field", 160),
        ("hypothesis", 1500),
        ("solver", 8000),
        ("verifier", 8000),
    ):
        if (
            not isinstance(value[name], str)
            or not value[name].strip()
            or len(value[name].encode()) > maximum
        ):
            raise ValueError("Invalid or oversized proposal component: " + name)
    for name, function, arity in (("solver", "solve", 1), ("verifier", "verify", 2)):
        tree = ast.parse(value[name])
        functions = [
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == function
        ]
        if len(functions) != 1:
            raise ValueError("Proposal must define " + function)
        args = functions[0].args
        if (
            len(args.posonlyargs) + len(args.args) != arity
            or args.vararg
            or args.kwarg
            or args.kwonlyargs
            or args.defaults
        ):
            raise ValueError("Invalid candidate function signature")
    if len(encoded(value)) > 20000:
        raise ValueError("Encoded proposal exceeds storage budget")
    return value


def validate_suite(value):
    if not isinstance(value, dict) or set(value) != {"provenance", "cases"}:
        raise ValueError("Reference suite needs provenance and cases")
    if (
        not isinstance(value["provenance"], str)
        or not 1 <= len(value["provenance"]) <= 1000
    ):
        raise ValueError("Reference provenance required")
    cases = value["cases"]
    if not isinstance(cases, list) or not 6 <= len(cases) <= 32:
        raise ValueError("Reference suite needs 6..32 cases")
    families, inputs = set(), set()
    for case in cases:
        if not isinstance(case, dict) or set(case) != {
            "family",
            "input",
            "expected",
            "wrong",
        }:
            raise ValueError("Invalid reference case")
        if not isinstance(case["family"], str) or not 1 <= len(case["family"]) <= 100:
            raise ValueError("Case family required")
        families.add(case["family"])
        item = encoded(case["input"])
        if item in inputs:
            raise ValueError("Duplicate reference input")
        inputs.add(item)
        if not isinstance(case["wrong"], list) or not 1 <= len(case["wrong"]) <= 3:
            raise ValueError("Each case needs independently supplied negative answers")
        expected = encoded(case["expected"])
        for answer in [case["input"], case["expected"], *case["wrong"]]:
            if len(encoded(answer)) > 512:
                raise ValueError("Oversized reference value")
        if any(encoded(answer) == expected for answer in case["wrong"]):
            raise ValueError("Negative answer equals reference answer")
    if len(families) < 3:
        raise ValueError("At least three reference families required")
    return value


def run_candidate(source, function, inputs):
    """Only input values, never expected labels or the suite path, enter the child."""
    invocation = f"{function}(*item)" if function == "verify" else f"{function}(item)"

    def code(batch):
        return (
            source
            + "\nimport json as _json\n"
            + "_inputs = _json.loads("
            + repr(encoded(batch).decode())
            + ")\n"
            + "print(_json.dumps(["
            + invocation
            + " for item in _inputs], allow_nan=False))\n"
        )

    batches: list[list[Any]] = []
    batch: list[Any] = []
    for item in inputs:
        if len(code(batch + [item]).encode()) > 25000:
            if not batch:
                raise ValueError("Candidate input exceeds sandbox source budget")
            batches.append(batch)
            batch = []
        batch.append(item)
    if batch:
        batches.append(batch)
    answers = []
    for batch in batches:
        # Pure computational proposals need only the standard library. Binding
        # the actual package could expose a reference placed inside that folder.
        with tempfile.TemporaryDirectory(prefix="ugin-research-empty-") as empty:
            result = sandbox_python(
                code(batch), allowed=True, package_directory=Path(empty)
            )
        if result["returncode"] != 0:
            raise ValueError(
                "Candidate failed inside sandbox: " + result["stderr"][:1200]
            )
        values = json.loads(result["stdout"])
        if not isinstance(values, list) or len(values) != len(batch):
            raise ValueError("Candidate returned an invalid answer count")
        encoded(values)
        if function == "verify" and any(type(v) is not bool for v in values):
            raise ValueError("Verifier must return explicit booleans")
        answers.extend(values)
    return answers


class ResearchLab:
    def __init__(self, root):
        self.root = private_location(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def submit(self, proposal, origin):
        validate_proposal(proposal)
        if not isinstance(origin, dict) or len(encoded(origin)) > 2000:
            raise ValueError("Bounded origin record required")
        identifier = secrets.token_hex(16)
        folder = self.root / identifier
        folder.mkdir(mode=0o700)
        record = {
            "schema": 1,
            "proposal": proposal,
            "origin": origin,
            "status": "unverified",
        }
        atomic_write(folder / "proposal.json", encoded(record))
        return identifier

    def folder(self, identifier):
        if (
            not isinstance(identifier, str)
            or len(identifier) != 32
            or any(c not in "0123456789abcdef" for c in identifier)
        ):
            raise ValueError("Invalid proposal identifier")
        folder = self.root / identifier
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError("Unknown proposal")
        return folder

    def evaluate(self, identifier, suite_path):
        folder = self.folder(identifier)
        record, proposal_sha = read_json(folder / "proposal.json", 24000)
        proposal = validate_proposal(record["proposal"])
        suite, suite_sha = read_json(private_location(suite_path), 60000)
        validate_suite(suite)
        review = folder / ("review-" + secrets.token_hex(16))
        review.mkdir()
        atomic_write(review / "reference.json", encoded(suite))
        report = {
            "schema": 1,
            "proposal_sha256": proposal_sha,
            "reference_sha256": suite_sha,
            "reference_provenance": suite["provenance"],
            "field": proposal["field"],
            "cases": len(suite["cases"]),
            "families": len({c["family"] for c in suite["cases"]}),
            "status": "failed",
            "solver_correct": 0,
            "verifier_false_positive": None,
            "verifier_false_negative": None,
            "permissions_changed": False,
            "scope": "This externally supplied reference suite only; independence and truth of its labels are not automatically established.",
        }
        try:
            cases = suite["cases"]
            answers = run_candidate(
                proposal["solver"], "solve", [c["input"] for c in cases]
            )
            correct = [
                encoded(a) == encoded(c["expected"]) for a, c in zip(answers, cases)
            ]
            report["solver_correct"] = sum(correct)
            report["failed_cases"] = [
                i for i, passed in enumerate(correct) if not passed
            ]
            challenges = []
            for case in cases:
                challenges.append(([case["input"], case["expected"]], True))
                challenges.extend(
                    ([case["input"], wrong], False) for wrong in case["wrong"]
                )
            secrets.SystemRandom().shuffle(challenges)
            decisions = run_candidate(
                proposal["verifier"], "verify", [v for v, _ in challenges]
            )
            false_positive = sum(
                decision and not expected
                for decision, (_, expected) in zip(decisions, challenges)
            )
            false_negative = sum(
                not decision and expected
                for decision, (_, expected) in zip(decisions, challenges)
            )
            report.update(
                verifier_false_positive=false_positive,
                verifier_false_negative=false_negative,
            )
            report["status"] = (
                "supported_on_reference"
                if all(correct) and not false_positive and not false_negative
                else "rejected_on_reference"
            )
        except Exception as exc:
            report["error"] = type(exc).__name__ + ": " + str(exc)[:1600]
        atomic_write(review / "report.json", encoded(report))
        from .knowledge import Knowledge
        from .store import Store

        store = Store(self.root / "research-memory.sqlite")
        try:
            Knowledge(store).add(
                "Forschungsvorschlag " + identifier,
                "Referenzprüfung " + suite_sha,
                encoded(
                    {
                        key: report[key]
                        for key in (
                            "status",
                            "cases",
                            "solver_correct",
                            "verifier_false_positive",
                            "verifier_false_negative",
                        )
                    }
                ).decode(),
                "review-sha256:" + hashlib.sha256(encoded(report)).hexdigest(),
            )
        finally:
            store.db.close()
        return report | {"review": review.name}

    def run_pending(self, suite_path, budget=1):
        """Prioritize dynamic proposals; never repeat the same reference automatically."""
        from .research_goals import GoalPolicy

        if type(budget) is not int or not 1 <= budget <= 8:
            raise ValueError("Owner experiment budget must be 1..8")
        suite, suite_sha = read_json(private_location(suite_path), 60000)
        validate_suite(suite)
        candidates, history = [], {}
        for folder in sorted(self.root.iterdir()):
            if len(folder.name) != 32 or any(
                c not in "0123456789abcdef" for c in folder.name
            ):
                continue
            self.folder(folder.name)
            reports = [
                read_json(path, 12000)[0]
                for path in sorted(folder.glob("review-*/report.json"))
            ]
            if any(r["reference_sha256"] == suite_sha for r in reports):
                continue
            candidates.append(folder.name)
            history[folder.name] = reports
            if len(candidates) == 32:
                break
        results: list[dict[str, Any]] = []
        while candidates and len(results) < budget:
            policy = GoalPolicy(candidates)
            for identifier in candidates:
                for prior in history[identifier]:
                    policy.observe(identifier, prior["solver_correct"], prior["cases"])
            selected = policy.choose()
            results.append(
                {"proposal_id": selected, **self.evaluate(selected, suite_path)}
            )
            candidates.remove(selected)
        return results

    def generate(self, bundle, topic, seconds=30):
        """Ask the actual own model. Invalid generations are preserved, not repaired."""
        from .modelbundle import inspect_bundle
        from .modeldata import file_digest
        from .modelsandbox import run_model_job

        if not isinstance(topic, str) or not 1 <= len(topic.encode()) <= 1000:
            raise ValueError("Bounded research topic required")
        metadata, _ = inspect_bundle(bundle)
        digest = file_digest(bundle)
        attempt = self.root / ("generation-" + secrets.token_hex(16))
        attempt.mkdir()
        prompts = {
            "field": "Name one research field for: ",
            "hypothesis": "State a falsifiable computational hypothesis about: ",
            "solver": "Write only Python def solve(x): for: ",
            "verifier": "Write only Python def verify(x, answer): returning bool for: ",
        }
        proposal: dict[str, str] = {}
        result = {
            "model_sha256": digest,
            "status": "invalid_generation",
            "proposal": proposal,
        }
        try:
            for name, instruction in prompts.items():
                prompt = instruction + topic
                if len(prompt.encode()) + 1 > metadata["config"]["context"]:
                    raise ValueError("Model context too small for proposal prompt")
                response = run_model_job(
                    {
                        "operation": "infer",
                        "prompt": prompt,
                        "max_new": 512,
                        "max_parameters": 1000000000,
                    },
                    {"candidate": bundle},
                    attempt / name,
                    seconds=seconds,
                )
                if response["model_sha256"] != digest or file_digest(bundle) != digest:
                    raise ValueError("Proposal model changed during generation")
                proposal[name] = response["answer"]
            result["proposal_id"] = self.submit(
                proposal, {"kind": "own_model_bundle", "sha256": digest}
            )
            result["status"] = "proposed_unverified"
        except Exception as exc:
            result["error"] = type(exc).__name__ + ": " + str(exc)[:1600]
        atomic_write(attempt / "generation.json", encoded(result))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("submit")
    p.add_argument("--proposal", required=True)
    p = commands.add_parser("generate")
    p.add_argument("--bundle", required=True)
    p.add_argument("--topic", required=True)
    p.add_argument("--seconds", type=int, default=30)
    p = commands.add_parser("evaluate")
    p.add_argument("--proposal-id", required=True)
    p.add_argument("--reference", required=True)
    p = commands.add_parser("run-pending")
    p.add_argument("--reference", required=True)
    p.add_argument("--budget", type=int, default=1)
    args = parser.parse_args()
    lab = ResearchLab(args.root)
    if args.command == "submit":
        value, digest = read_json(args.proposal, 20000)
        result = {
            "proposal_id": lab.submit(value, {"kind": "owner_import", "sha256": digest})
        }
    elif args.command == "generate":
        result = lab.generate(args.bundle, args.topic, args.seconds)
    elif args.command == "run-pending":
        result = lab.run_pending(args.reference, args.budget)
    else:
        result = lab.evaluate(args.proposal_id, args.reference)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Owner-controlled model registry. No activation API is exposed to model text."""

import argparse
import fcntl
import json
import math
import os
import re
import secrets
import shutil
from contextlib import contextmanager
from pathlib import Path

from .common import atomic_write, canonical
from .modelbundle import inspect_bundle
from .modeldata import file_digest
from .modelsandbox import run_model_job


def comparison_allowed(report):
    try:
        if report["audit_families_not_disclosed"] is not True:
            return False
        before, after = report["baseline"], report["candidate"]
        if set(before["domains"]) != set(after["domains"]) or not set(
            report["required_domains"]
        ) <= set(before["domains"]):
            return False
        for metrics in (before, after):
            if type(metrics["families"]) is not int or metrics["families"] < 4:
                return False
            if type(metrics["examples"]) is not int or metrics["examples"] < 12:
                return False
            for row in [metrics, *metrics["domains"].values()]:
                if (
                    any(
                        type(row[k]) is not int for k in ("tokens", "examples", "exact")
                    )
                    or row["examples"] < 2
                    or row["tokens"] < row["examples"]
                    or not 0 <= row["exact"] <= row["examples"]
                    or type(row["nll"]) not in (int, float)
                    or not math.isfinite(row["nll"])
                    or row["nll"] < 0
                ):
                    return False
            if any(
                sum(v[k] for v in metrics["domains"].values()) != metrics[k]
                for k in ("tokens", "examples", "exact")
            ):
                return False
        if before["families"] != after["families"]:
            return False
        for a, b in [
            (before, after),
            *((before["domains"][d], after["domains"][d]) for d in before["domains"]),
        ]:
            if (
                a["tokens"] != b["tokens"]
                or a["examples"] != b["examples"]
                or b["exact"] < a["exact"]
                or b["nll"] > a["nll"] * 1.02 + 1e-9
            ):
                return False
        return (
            after["exact"] >= before["exact"] + 1
            and after["nll"] <= before["nll"] * 0.99
        )
    except (KeyError, TypeError, ValueError):
        return False


def subjects_allowed(report, among=None):
    """Decision 17, per-subject experts: the subjects (``among`` those the
    report's baseline answers today) in which the candidate may answer. A
    subject with a regression keeps its model; the others switch if together
    they pass the whole-model rule. Every subject: the whole-model takeover."""
    try:
        before, after = report["baseline"], report["candidate"]
        chosen = sorted(
            name
            for name, old in before["domains"].items()
            if (among is None or name in among)
            and after["domains"][name]["exact"] >= old["exact"]
            and after["domains"][name]["nll"] <= old["nll"] * 1.02 + 1e-9
        )

        def part(metrics):
            rows = [metrics["domains"][name] for name in chosen]
            tokens = sum(row["tokens"] for row in rows)
            return {
                "families": metrics["families"],
                "domains": {name: metrics["domains"][name] for name in chosen},
                "tokens": tokens,
                "examples": sum(row["examples"] for row in rows),
                "exact": sum(row["exact"] for row in rows),
                "nll": sum(row["nll"] * row["tokens"] for row in rows) / tokens,
            }

        narrowed = report | {
            "baseline": part(before), "candidate": part(after), "required_domains": chosen}
        return chosen if comparison_allowed(narrowed) else []
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return []


class Registry:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ("reviews", "assets"):
            (self.root / name).mkdir(exist_ok=True)

    @contextmanager
    def lock(self):
        with (self.root / "registry.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def active(self):
        path = self.root / "active.json"
        return json.loads(path.read_text()) if path.exists() else None

    def subjects(self):
        """Subject -> descriptor of the model that answers it instead of the
        whole-model takeover (or, without one, the old chat model)."""
        path = self.root / "subjects.json"
        return json.loads(path.read_text())["subjects"] if path.exists() else {}

    def assess(
        self,
        candidate,
        training,
        audit,
        baseline=None,
        limit=128,
        seconds=300,
        memory_mib=4096,
        max_parameters=1000000000,
        prior_training_data=(),
        expected_config=None,
        expected_steps=None,
        initializer_bundle=None,
        reference_baseline=None,
        expected_settings=None,
        champion=None,
    ):
        if (
            type(limit) is not int
            or not 12 <= limit <= 256
            or type(max_parameters) is not int
            or max_parameters <= 0
        ):
            raise ValueError("Invalid audit limits")
        if (expected_config is None) != (expected_steps is None):
            raise ValueError(
                "Expected architecture and step count are required together"
            )
        if expected_config is not None:
            from .modelbundle import shapes

            shapes(expected_config, max_parameters)
            if type(expected_steps) is not int or expected_steps < 1:
                raise ValueError("Expected step count must be positive")
        if expected_settings is not None:
            from .trainsettings import validate_checkpoint_settings

            expected_settings = validate_checkpoint_settings(expected_settings)
        current = self.active()
        if reference_baseline is not None and (current or baseline is not None):
            raise ValueError(
                "Reference comparisons require an empty registry and no legacy baseline"
            )
        champions = {v["bundle_sha256"]: v for v in self.subjects().values()}
        if champion is not None:
            # Against the model that answers some subjects today (decision 17).
            if champion not in champions or baseline is not None or reference_baseline:
                raise ValueError("Champion comparisons need an active subject model only")
            baseline = self.root / "assets" / (champion + ".npz")
            baseline_kind, required = "bundle", []
            anchor = champions[champion]["legacy_anchor_sha256"]
        elif current:
            if baseline is not None:
                raise ValueError("Active registry model is the mandatory baseline")
            baseline = self.root / "assets" / (current["bundle_sha256"] + ".npz")
            baseline_kind = "bundle"
            required = current["coverage_domains"]
            anchor = current["legacy_anchor_sha256"]
        elif reference_baseline is not None:
            baseline = reference_baseline
            baseline_kind, required = "reference_bundle", []
            anchor = file_digest(baseline)
        else:
            if baseline is None:
                raise ValueError(
                    "Initial assessment requires the current legacy checkpoint"
                )
            baseline_kind, required = "legacy", []
            anchor = file_digest(baseline)
        files = {
            "candidate": candidate,
            "baseline": baseline,
            "training": training,
            "dataset": audit,
        }
        if initializer_bundle is not None:
            files["initializer"] = initializer_bundle
        if len(prior_training_data) > 31:
            raise ValueError(
                "Legacy bootstrap accepts at most 32 files; use a verified lineage initializer for longer histories"
            )
        files.update({f"prior{i}": path for i, path in enumerate(prior_training_data)})
        fingerprints = {key: file_digest(path) for key, path in files.items()}
        review = secrets.token_hex(16)
        destination = self.root / "reviews" / review
        report = run_model_job(
            {
                "operation": "assess",
                "prior_count": len(prior_training_data),
                "baseline_kind": baseline_kind,
                "limit": limit,
                "max_parameters": max_parameters,
                "expected_config": expected_config,
                "expected_steps": expected_steps,
                "has_initializer": initializer_bundle is not None,
                "expected_settings": expected_settings,
            },
            files,
            destination,
            seconds=seconds,
            memory_mib=memory_mib,
        )
        if expected_config is not None and (
            report["config"] != expected_config
            or type(report["steps"]) is not int
            or report["steps"] != expected_steps
        ):
            raise ValueError("Candidate differs from approved architecture or steps")
        if expected_settings is not None:
            actual_settings = validate_checkpoint_settings(report.get("settings"))
            if actual_settings != expected_settings:
                raise ValueError("Candidate differs from approved training settings")
        for name, field in {
            "candidate": "candidate_sha256",
            "baseline": "baseline_sha256",
            "training": "training_sha256",
            "dataset": "audit_sha256",
        }.items():
            if (
                report[field] != fingerprints[name]
                or file_digest(files[name]) != fingerprints[name]
            ):
                raise ValueError("Model or data changed during assessment")
        if any(file_digest(path) != fingerprints[key] for key, path in files.items()):
            raise ValueError("Training history changed or differs")
        bundle = destination / "model.npz"
        if bundle.is_symlink() or file_digest(bundle) != report["bundle_sha256"]:
            raise ValueError("Invalid staged model bundle")
        metadata, _ = inspect_bundle(bundle, max_parameters)
        if (
            metadata["source_sha256"] != fingerprints["candidate"]
            or metadata["config"] != report["config"]
        ):
            raise ValueError("Bundle provenance mismatch")
        # Independently rebuild the expected family closure from owner-supplied
        # evidence. Worker reports alone cannot erase or replace old ancestry.
        from types import SimpleNamespace

        from .lineage import summary, verify_extension
        from .modelbundle import bundle_lineage

        staged = bundle_lineage(bundle, max_parameters)
        candidate_provenance = SimpleNamespace(
            training_lineage=staged,
            training_history=metadata["training_history"],
            history_complete=metadata["history_complete"],
        )
        initializer_provenance = None
        if initializer_bundle is not None:
            init_metadata, _ = inspect_bundle(initializer_bundle, max_parameters)
            initializer_provenance = SimpleNamespace(
                training_lineage=bundle_lineage(initializer_bundle, max_parameters),
                training_history=init_metadata["training_history"],
                history_complete=init_metadata["history_complete"],
            )
        verified = verify_extension(
            candidate_provenance, training, initializer_provenance, prior_training_data
        )
        if (
            verified != staged
            or report.get("lineage") != summary(verified)
            or report.get("initializer_sha256") != fingerprints.get("initializer")
            or any(
                file_digest(path) != fingerprints[key] for key, path in files.items()
            )
        ):
            raise ValueError(
                "Independent lineage reconstruction or initializer binding failed"
            )
        if required:
            report["required_domains"] = required
        report.update(
            review=review,
            legacy_anchor_sha256=anchor,
            baseline_kind=baseline_kind,
            resources={
                "seconds": min(seconds, 120),
                "memory_mib": memory_mib,
                "max_parameters": max_parameters,
            },
        )
        report["passed"] = comparison_allowed(report)
        atomic_write(destination / "assessment.json", canonical(report))
        return report

    def activate(self, review, subjects=False):
        """Whole-model takeover, or with ``subjects`` (True, or the names the
        candidate may take: an expert only its own subject) the takeover of
        exactly the subjects that ``subjects_allowed`` grants among them;
        every other subject keeps its model."""
        policy = self.root.parent / "policy.json"
        if (
            policy.is_symlink()
            or not policy.is_file()
            or json.loads(policy.read_text()).get("allow_model_promotion") is not True
        ):
            raise ValueError("Owner policy does not allow model promotion")
        if not re.fullmatch(r"[0-9a-f]{32}", review):
            raise ValueError("Invalid review identifier")
        folder = self.root / "reviews" / review
        report = json.loads((folder / "assessment.json").read_text())
        if not subjects and (
            report.get("passed") is not True or not comparison_allowed(report)
        ):
            raise ValueError(
                "Candidate did not pass independent regression/gain checks"
            )
        staged = folder / "model.npz"
        if staged.is_symlink() or file_digest(staged) != report["bundle_sha256"]:
            raise ValueError("Reviewed bundle changed")
        metadata, _ = inspect_bundle(staged, report["resources"]["max_parameters"])
        if metadata["source_sha256"] != report["candidate_sha256"]:
            raise ValueError("Reviewed source differs")
        with self.lock():
            current = self.active()
            champions = self.subjects()
            granted = []
            if subjects:
                # Only where the report's baseline is what answers today.
                served = current["bundle_sha256"] if current else None
                compared = {"legacy": None, "bundle": report["baseline_sha256"]}.get(
                    report["baseline_kind"], ""
                )
                among = [
                    name
                    for name in report["baseline"]["domains"]
                    if (champions.get(name, {}).get("bundle_sha256") or served) == compared
                    and (subjects is True or name in subjects)
                ]
                granted = subjects_allowed(report, among)
                if not granted:
                    raise ValueError("Candidate is not better in any subject it could take")
            elif (
                current
                and (
                    report["baseline_kind"] != "bundle"
                    or report["baseline_sha256"] != current["bundle_sha256"]
                )
            ) or (not current and report["baseline_kind"] != "legacy"):
                raise ValueError("Assessment baseline is stale; reassess")
            target = self.root / "assets" / (report["bundle_sha256"] + ".npz")
            if not target.exists():
                # Create a separate copy: a writable review inode must not alter an active asset.
                with staged.open("rb") as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
                    output.flush()
                    os.fsync(output.fileno())
                target.chmod(0o644)
            if file_digest(target) != report["bundle_sha256"]:
                raise ValueError("Active asset digest mismatch")
            descriptor = {
                key: report[key]
                for key in (
                    "bundle_sha256",
                    "candidate_sha256",
                    "legacy_anchor_sha256",
                    "config",
                    "parameters",
                    "steps",
                    "resources",
                )
            }
            descriptor.update(
                schema=1,
                coverage_domains=sorted(report["candidate"]["domains"]),
                review=review,
                assessment_sha256=file_digest(folder / "assessment.json"),
            )
            if subjects:
                champions.update(dict.fromkeys(granted, descriptor))
                atomic_write(
                    self.root / "subjects.json",
                    canonical({"schema": 1, "subjects": champions}),
                    mode=0o644,
                )
                return descriptor | {"subjects": granted}
            if current:
                atomic_write(
                    self.root / "previous.json", canonical(current), mode=0o644
                )
            atomic_write(self.root / "active.json", canonical(descriptor), mode=0o644)
            return descriptor

    def rollback(self):
        with self.lock():
            previous = json.loads((self.root / "previous.json").read_text())
            path = self.root / "assets" / (previous["bundle_sha256"] + ".npz")
            if file_digest(path) != previous["bundle_sha256"]:
                raise ValueError("Rollback asset corrupted")
            current = self.active()
            if current:
                atomic_write(
                    self.root / "previous.json", canonical(current), mode=0o644
                )
            atomic_write(self.root / "active.json", canonical(previous), mode=0o644)
            return previous

    def disable(self):
        with self.lock():
            current = self.active()
            if current:
                atomic_write(
                    self.root / "previous.json", canonical(current), mode=0o644
                )
                (self.root / "active.json").unlink()
            (self.root / "subjects.json").unlink(missing_ok=True)
            return {"backend": "legacy", "configured": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("assess")
    p.add_argument("--candidate", required=True)
    p.add_argument("--training-data", required=True)
    p.add_argument("--prior-training-data", action="append", default=[])
    p.add_argument("--audit-data", required=True)
    p.add_argument("--baseline")
    p.add_argument("--initializer-bundle")
    p.add_argument("--reference-baseline")
    p.add_argument("--limit", type=int, default=128)
    p.add_argument("--seconds", type=int, default=300)
    p.add_argument("--memory-mib", type=int, default=4096)
    p.add_argument("--max-parameters", type=int, default=1000000000)
    p.add_argument("--expected-config")
    p.add_argument("--expected-steps", type=int)
    p.add_argument(
        "--expected-settings", help="JSON file with complete checkpoint settings"
    )
    p = sub.add_parser("activate")
    p.add_argument("--review", required=True)
    p.add_argument("--subjects", action="store_true",
                   help="only the subjects without regression (decision 17)")
    sub.add_parser("rollback")
    sub.add_parser("disable")
    sub.add_parser("status")
    args = parser.parse_args()
    registry = Registry(args.registry)
    if args.command == "assess":
        expected_config = None
        if args.expected_config:
            from dataclasses import asdict

            from .modeltypes import configuration

            expected_config = asdict(
                configuration(json.loads(Path(args.expected_config).read_text()))
            )
        result = registry.assess(
            args.candidate,
            args.training_data,
            args.audit_data,
            args.baseline,
            args.limit,
            args.seconds,
            args.memory_mib,
            args.max_parameters,
            args.prior_training_data,
            expected_config,
            args.expected_steps,
            initializer_bundle=args.initializer_bundle,
            reference_baseline=args.reference_baseline,
            expected_settings=json.loads(Path(args.expected_settings).read_text())
            if args.expected_settings
            else None,
        )
    elif args.command == "activate":
        result = registry.activate(args.review, args.subjects)
    elif args.command == "rollback":
        result = registry.rollback()
    elif args.command == "disable":
        result = registry.disable()
    else:
        result = registry.active()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

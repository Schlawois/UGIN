"""Fixed sandbox entry point. No network client, approvals or tool execution."""

import json
import math
import sys
from pathlib import Path

# Executed as an isolated script with -I, using only the mounted UGIN package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def measure(model, data, indices, legacy=False):
    import numpy as np
    import torch

    from ugin.modeldata import prompt
    from ugin.modeltrain import batch, loss_sum

    domains: dict[str, dict[str, float]] = {}
    families = set()
    for index in indices:
        tokens, labels, row = data[index]
        families.add(row["family"])
        if len(row["answer"].encode()) > 1024:
            raise ValueError("Audit answer exceeds the fixed evaluation budget")
        if legacy:
            if len(tokens) > model.arch.context:
                raise ValueError(
                    "Audit exceeds baseline context; comparison incomplete"
                )
            logits = model.forward(np.asarray([tokens]), [row["domain"]])[0]
            mask = np.asarray(labels) != -100
            selected = logits[mask].astype(np.float64)
            selected -= selected.max(axis=-1, keepdims=True)
            loss = float(
                (
                    np.log(np.exp(selected).sum(-1))
                    - selected[np.arange(mask.sum()), np.asarray(labels)[mask]]
                ).sum()
            )
            count = int(mask.sum())
            answer = model.generate(
                prompt(row["question"], row["domain"]),
                row["domain"],
                max_tokens=min(512, len(row["answer"].encode()) + 1),
            )
            exact = answer == row["answer"]
        else:
            with torch.no_grad():
                x, y = batch(data, [index], torch.device("cpu"))
                value, count = loss_sum(model, x, y)
                loss = float(value)
                generated = model.generate(
                    row["prefix"], len(row["answer"].encode()) + 1
                )
                exact = generated == list(row["answer"].encode()) + [257]
        if not math.isfinite(loss):
            raise ValueError("Nonfinite audit result")
        record = domains.setdefault(
            row["domain"], {"loss": 0.0, "tokens": 0, "examples": 0, "exact": 0}
        )
        record["loss"] += loss
        record["tokens"] += count
        record["examples"] += 1
        record["exact"] += int(exact)
    total = {
        key: sum(v[key] for v in domains.values())
        for key in ("loss", "tokens", "examples", "exact")
    }
    for record in [total, *domains.values()]:
        record["nll"] = record.pop("loss") / record["tokens"]
    return total | {"domains": domains, "families": len(families)}


def main():
    import torch

    from ugin.modelbundle import (
        bundle_lineage,
        export_bundle,
        inspect_bundle,
        load_bundle,
    )
    from ugin.modeldata import Dataset, file_digest
    from ugin.modeltrain import load_checkpoint

    torch.set_num_threads(1)
    request = json.loads(Path("/input/request.json").read_text())
    maximum = request["max_parameters"]
    if request["operation"] == "infer":
        model, _ = load_bundle("/input/candidate", maximum)
        text = request["prompt"]
        if (
            not isinstance(text, str)
            or len(text.encode()) > 16000
            or not 1 <= request["max_new"] <= 512
        ):
            raise ValueError("Invalid inference budget")
        tokens = [256, *text.encode()]
        generated = model.generate(tokens, request["max_new"])
        raw = bytes(t for t in generated if t < 256).decode("utf-8", errors="replace")
        answer = "".join(c for c in raw if c in "\n\t" or ord(c) >= 32).replace(
            "\x7f", ""
        )
        report = {"answer": answer, "model_sha256": file_digest("/input/candidate")}
    else:
        candidate_sha = file_digest("/input/candidate")
        candidate, state = load_checkpoint("/input/candidate", torch.device("cpu"))
        if request.get("expected_config") is not None and (
            state["config"] != request["expected_config"]
            or type(state["step"]) is not int
            or state["step"] != request["expected_steps"]
        ):
            raise ValueError("Candidate differs from approved architecture or steps")
        if request.get("expected_settings") is not None:
            from ugin.trainsettings import validate_checkpoint_settings

            expected = validate_checkpoint_settings(request["expected_settings"])
            actual_settings = validate_checkpoint_settings(state["settings"])
            if actual_settings != expected:
                raise ValueError("Candidate differs from approved training settings")
        if candidate.config.parameters() > maximum:
            raise ValueError("Candidate exceeds authorized parameter count")
        if state["data_sha256"] != file_digest("/input/training"):
            raise ValueError(
                "Candidate training dataset does not match owner reference"
            )
        data = Dataset("/input/dataset", "validation", candidate.config.context)
        paths = [
            "/input/training",
            *[f"/input/prior{i}" for i in range(request.get("prior_count", 0))],
        ]
        from types import SimpleNamespace

        from ugin.lineage import ensure_unseen, summary, verify_extension

        initializer = None
        if request.get("has_initializer"):
            metadata, _ = inspect_bundle("/input/initializer", maximum)
            initializer = SimpleNamespace(
                training_lineage=bundle_lineage("/input/initializer", maximum),
                training_history=metadata["training_history"],
                history_complete=metadata["history_complete"],
            )
        lineage = verify_extension(candidate, "/input/training", initializer, paths[1:])
        try:
            count = min(len(data), request["limit"])
            indices = [i * len(data) // count for i in range(count)]
            families = {data[i][2]["family"] for i in indices}
            ensure_unseen(lineage, families)
            if request["baseline_kind"] == "legacy":
                from ugin.corpus import START_DOMAINS
                from ugin.textbrain import TextBrain

                baseline = TextBrain.decode(Path("/input/baseline").read_bytes())
                required = sorted(set(START_DOMAINS) | set(baseline.adapters))
            else:
                baseline, _ = load_bundle("/input/baseline", maximum)
                required = []
                baseline_lineage = bundle_lineage("/input/baseline", maximum)
                if (
                    request["baseline_kind"] == "reference_bundle"
                    or summary(baseline_lineage)["families_complete"]
                ):
                    ensure_unseen(baseline_lineage, families)
            before = measure(
                baseline, data, indices, request["baseline_kind"] == "legacy"
            )
            after = measure(candidate.eval(), data, indices)
            report = {
                "baseline": before,
                "candidate": after,
                "candidate_sha256": candidate_sha,
                "baseline_sha256": file_digest("/input/baseline"),
                "audit_sha256": file_digest("/input/dataset"),
                "lineage": summary(lineage),
                "initializer_sha256": file_digest("/input/initializer")
                if initializer
                else None,
                "training_sha256": file_digest("/input/training"),
                "parameters": candidate.config.parameters(),
                "steps": state["step"],
                "config": state["config"],
                "audit_families_not_disclosed": True,
                "required_domains": required,
            }
            if request.get("expected_settings") is not None:
                report["settings"] = actual_settings
            export_bundle(candidate, "/output/model.npz", candidate_sha, maximum)
            report["bundle_sha256"] = file_digest("/output/model.npz")
        finally:
            data.close()
    Path("/output/report.json").write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()

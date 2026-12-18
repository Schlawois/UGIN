"""Fixed bounded bridge from a learning round to research and graph experiments."""

import argparse
import hashlib
import json
from pathlib import Path

from .common import atomic_write, canonical


def explore(
    bundle,
    data,
    output,
    topic,
    reference=None,
    steps=2,
    seconds=120,
    research_home=None,
    prior=None,
    device="cpu",
):
    from .graphlab import export_main, propose, search
    from .modelbundle import inspect_bundle
    from .researchlab import ResearchLab

    if type(steps) is not int or not 1 <= steps <= 32:
        raise ValueError("Exploration budget must be 1..32 updates per graph")
    metadata, _ = inspect_bundle(bundle)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    lab = ResearchLab(Path(research_home) if research_home else output / "research")
    generated = lab.generate(bundle, topic, seconds=min(15, max(1, seconds // 6)))
    checked = lab.run_pending(reference, budget=1) if reference else []
    seed = int(hashlib.sha256(Path(bundle).read_bytes()).hexdigest()[:8], 16) % (2**31)
    graphs = propose(
        context=metadata["config"]["context"], width=16, count=2, seed=seed
    )
    reused_prior = False
    if prior:
        observation = json.loads(Path(prior).read_text())
        exported = observation.get("architecture_export")
        if exported:
            previous = exported["config"]["spec"]
            from .modelconfig import describe

            describe(previous)
            if (
                previous["context"] == metadata["config"]["context"]
                and previous not in graphs
            ):
                graphs[0] = previous
                reused_prior = True
    graph_report = search(
        graphs,
        data,
        output / "graphs",
        steps=steps,
        seconds=seconds,
        eval_limit=48,
        device=device,
    )
    exported = None
    if graph_report["selected"]:
        exported = export_main(
            output / "graphs" / graph_report["selected"]["trial"],
            output / "architecture-candidate.npz",
        )
    result = {
        "research_generation": generated,
        "research_reviews": checked,
        "architecture_search": graph_report,
        "architecture_export": exported,
        "prior_validation_selected_structure_reused": reused_prior,
        "main_model_activated": False,
        "scope": "Learned proposals may be invalid; graph search is bounded structural exploration; validation selection requires independent final acceptance",
    }
    atomic_write(output / "report.json", canonical(result))
    return {
        "report_sha256": hashlib.sha256(
            (output / "report.json").read_bytes()
        ).hexdigest(),
        "main_model_activated": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--reference")
    parser.add_argument("--research-home")
    parser.add_argument("--prior")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    print(json.dumps(explore(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()

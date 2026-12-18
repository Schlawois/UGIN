"""Owner-created architecture candidates. No source execution or main activation."""

import argparse
import json
from pathlib import Path


def reshape(model, config, max_parameters=1000000000):
    import torch

    from .modeltypes import build_model

    config.validate()
    if config.parameters() > max_parameters:
        raise ValueError("Candidate exceeds parameter budget")
    candidate = build_model(config).to(model.embedding.weight.device)
    copied = 0
    with torch.no_grad():
        old, new = model.state_dict(), candidate.state_dict()
        for key, target in new.items():
            if key not in old or len(target.shape) != len(old[key].shape):
                continue
            slices = tuple(
                slice(0, min(a, b)) for a, b in zip(target.shape, old[key].shape)
            )
            target[slices].copy_(old[key][slices])
            copied += target[slices].numel()
    candidate.training_history = list(getattr(model, "training_history", []))
    candidate.history_complete = getattr(model, "history_complete", False)
    if hasattr(model, "training_lineage"):
        candidate.training_lineage = model.training_lineage
    return candidate, {
        "copied_parameters": copied,
        "total_parameters": config.parameters(),
        "behavior_preserved": False,
        "requires_retraining_and_review": True,
    }


def main():
    import torch

    from .modeltrain import load_checkpoint, save_checkpoint
    from .modeltypes import configuration

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-parameters", type=int, default=1000000000)
    args = p.parse_args()
    original, state = load_checkpoint(args.checkpoint, torch.device("cpu"))
    model, report = reshape(
        original,
        configuration(json.loads(Path(args.config).read_text())),
        args.max_parameters,
    )
    save_checkpoint(
        Path(args.output), model, None, 0, state["data_sha256"], {}, torch.Generator()
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()

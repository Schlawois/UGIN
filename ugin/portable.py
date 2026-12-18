"""Portable data home. Paths are derived locally, never embedded in manifests."""

import argparse
import json
import os
import uuid
from pathlib import Path

DIRECTORIES = ("state", "datasets", "models", "runs", "reports", "network", "workers")


def initialize(home):
    root = Path(home).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = root / "ugin-home.json"
    if manifest.exists():
        value = json.loads(manifest.read_text())
        if value.get("schema") != 1:
            raise ValueError("Unknown home format")
    else:
        value = {
            "schema": 1,
            "identity": str(uuid.uuid4()),
            "directories": list(DIRECTORIES),
        }
        with manifest.open("x") as stream:
            json.dump(value, stream, indent=2)
    for name in DIRECTORIES:
        (root / name).mkdir(exist_ok=True, mode=0o700)
    return root


def state_default():
    """UGIN_HOME, else the project's UGINDATA (decision 16: one data folder).
    An existing state of the old default location is kept, never moved."""
    home = os.environ.get("UGIN_HOME")
    if home:
        return str(initialize(home) / "state")
    legacy = Path.home() / ".local/share/ugin-onebrain-v010"
    if legacy.is_dir():
        return str(legacy)
    return str(initialize(Path(__file__).resolve().parent.parent / "UGINDATA") / "state")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", required=True)
    args = parser.parse_args()
    root = initialize(args.home)
    print(
        json.dumps(
            {
                "home": str(root),
                "state": str(root / "state"),
                "migration": "Stop all UGIN services and workers before copying this complete folder; recreate runtime sockets and OS service paths on the destination.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

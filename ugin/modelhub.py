"""Portable owner hub and explicit offline worker jobs. No network listener."""

import argparse
import json
import shutil
import uuid
from pathlib import Path

from .modeldata import file_digest


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def initialize(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Choose an empty UGIN home folder")
    for name in (
        "datasets",
        "models",
        "jobs",
        "candidates",
        "reports",
        "private",
        "legacy-state",
    ):
        (root / name).mkdir()
    write_json(
        root / "ugin-home.json",
        {
            "schema": 1,
            "hub_id": str(uuid.uuid4()),
            "role": "owner",
            "paths": "relative",
            "note": "Stop all processes before moving this complete directory. Worker jobs never include private or legacy-state.",
        },
    )
    return root


def identity(root):
    value = json.loads((Path(root) / "ugin-home.json").read_text(encoding="utf-8"))
    if value["schema"] != 1 or value["role"] != "owner":
        raise ValueError("Not an owner hub")
    uuid.UUID(value["hub_id"])
    return value["hub_id"]


def make_job(root, data, config, steps, batch=4, accumulate=4):
    if any(type(v) is not int or v <= 0 for v in (steps, batch, accumulate)):
        raise ValueError("Invalid job budget")
    hub_id = identity(root)
    job_id = str(uuid.uuid4())
    destination = Path(root) / "jobs" / job_id
    destination.mkdir()
    shutil.copyfile(data, destination / "data.sqlite")
    shutil.copyfile(config, destination / "config.json")
    payload = {
        "schema": 1,
        "hub_id": hub_id,
        "job_id": job_id,
        "kind": "train_from_scratch",
        "data_sha256": file_digest(destination / "data.sqlite"),
        "config_sha256": file_digest(destination / "config.json"),
        "steps": steps,
        "batch": batch,
        "accumulate": accumulate,
    }
    write_json(destination / "job.json", payload)
    # The separate owner copy is authoritative, never the worker's job declaration.
    write_json(Path(root) / "private" / f"{job_id}.json", payload)
    return destination


def work(job_path, device="cpu", precision="float32"):
    import sys

    from .modeltrain import main as train_main

    job_path = Path(job_path)
    job = json.loads((job_path / "job.json").read_text(encoding="utf-8"))
    if job["schema"] != 1 or job["kind"] != "train_from_scratch":
        raise ValueError("Unsupported worker job")
    for key, filename in (
        ("data_sha256", "data.sqlite"),
        ("config_sha256", "config.json"),
    ):
        if file_digest(job_path / filename) != job[key]:
            raise ValueError("Job input hash mismatch")
    if any(
        type(job[k]) is not int or job[k] <= 0 for k in ("steps", "batch", "accumulate")
    ):
        raise ValueError("Invalid job budget")
    output = job_path / "result"
    old = sys.argv
    try:
        sys.argv = [
            "ugin.modeltrain",
            "train",
            "--data",
            str(job_path / "data.sqlite"),
            "--config",
            str(job_path / "config.json"),
            "--output",
            str(output),
            "--steps",
            str(job["steps"]),
            "--batch",
            str(job["batch"]),
            "--accumulate",
            str(job["accumulate"]),
            "--device",
            device,
            "--precision",
            precision,
        ]
        train_main()
    finally:
        sys.argv = old
    checkpoint = output / f"step-{job['steps']:09d}.pt"
    write_json(
        output / "receipt.json",
        {
            "schema": 1,
            "hub_id": job["hub_id"],
            "job_id": job["job_id"],
            "checkpoint": checkpoint.name,
            "sha256": file_digest(checkpoint),
        },
    )
    return output


def receive(root, result):
    root, result = Path(root), Path(result)
    hub_id = identity(root)
    receipt = json.loads((result / "receipt.json").read_text(encoding="utf-8"))
    job_id = str(uuid.UUID(receipt["job_id"]))
    owner = json.loads(
        (root / "private" / f"{job_id}.json").read_text(encoding="utf-8")
    )
    if (
        receipt["schema"] != 1
        or receipt["hub_id"] != hub_id
        or owner["hub_id"] != hub_id
    ):
        raise ValueError("Result belongs to another owner")
    expected = f"step-{owner['steps']:09d}.pt"
    if receipt["checkpoint"] != expected:
        raise ValueError("Unexpected checkpoint filename")
    checkpoint = result / expected
    if (
        checkpoint.is_symlink()
        or not checkpoint.is_file()
        or file_digest(checkpoint) != receipt["sha256"]
    ):
        raise ValueError("Result file mismatch")
    destination = root / "candidates" / job_id
    destination.mkdir()  # replay cannot overwrite an earlier candidate
    shutil.copyfile(checkpoint, destination / expected)
    if file_digest(destination / expected) != receipt["sha256"]:
        raise ValueError("File changed during transfer")
    write_json(destination / "receipt.json", receipt)
    write_json(
        destination / "status.json",
        {
            "status": "untrusted_candidate",
            "job": owner,
            "needs": "Local model/data/config verification and independent evaluation. Hashes are integrity checks, not proof of honest computation. No production import.",
        },
    )
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init")
    p.add_argument("--home", required=True)
    p = sub.add_parser("job")
    p.add_argument("--home", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accumulate", type=int, default=4)
    p = sub.add_parser("work")
    p.add_argument("--job", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--precision", choices=("float32", "bfloat16"), default="float32")
    p = sub.add_parser("receive")
    p.add_argument("--home", required=True)
    p.add_argument("--result", required=True)
    args = parser.parse_args()
    if args.command == "init":
        result = initialize(args.home)
    elif args.command == "job":
        result = make_job(
            args.home, args.data, args.config, args.steps, args.batch, args.accumulate
        )
    elif args.command == "work":
        result = work(args.job, args.device, args.precision)
    else:
        result = receive(args.home, args.result)
    print(result)


if __name__ == "__main__":
    main()

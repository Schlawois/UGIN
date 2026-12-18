"""Exact, bounded binary provenance for long sequences of training datasets.

Dataset hashes retain first-seen order. Family hashes are sorted for exact
membership checks; no Bloom filter, truncation, or forgotten source hashes.
"""

import hashlib
import itertools
import sqlite3
import struct
from bisect import bisect_left
from pathlib import Path

from .modeldata import file_digest

MAX_DATASETS = 65536
MAX_FAMILIES = 262144
HEADER = struct.Struct(">8sBII")
MAGIC = b"UGINLIN1"
MAX_BYTES = HEADER.size + 32 * (MAX_DATASETS + MAX_FAMILIES)


def parse(payload):
    if not isinstance(payload, bytes) or not HEADER.size <= len(payload) <= MAX_BYTES:
        raise ValueError("Invalid bounded lineage payload")
    magic, complete, datasets, families = HEADER.unpack_from(payload)
    if (
        magic != MAGIC
        or complete not in (0, 1)
        or datasets > MAX_DATASETS
        or families > MAX_FAMILIES
        or len(payload) != HEADER.size + 32 * (datasets + families)
    ):
        raise ValueError("Invalid lineage header or size")
    values = tuple(payload[i : i + 32] for i in range(HEADER.size, len(payload), 32))
    sources, known = values[:datasets], values[datasets:]
    if len(set(sources)) != datasets or any(
        a >= b for a, b in itertools.pairwise(known)
    ):
        raise ValueError("Duplicate dataset or unsorted/duplicate family hashes")
    return sources, known, bool(complete)


def encode(datasets, families, complete):
    if type(complete) is not bool:
        raise ValueError("Invalid lineage completeness marker")
    if len(datasets) > MAX_DATASETS or len(families) > MAX_FAMILIES:
        raise ValueError(
            "Exact lineage storage budget exhausted; no history was discarded"
        )
    if any(not isinstance(x, bytes) or len(x) != 32 for x in (*datasets, *families)):
        raise ValueError("Lineage values must be SHA256 bytes")
    payload = (
        HEADER.pack(MAGIC, int(complete), len(datasets), len(families))
        + b"".join(datasets)
        + b"".join(families)
    )
    parse(payload)
    return payload


def empty():
    return encode((), (), True)


def legacy(history, history_complete):
    # Imported legacy metadata proves dataset IDs, but contains no family closure.
    if (
        not isinstance(history, list)
        or len(history) > MAX_DATASETS
        or type(history_complete) is not bool
        or any(
            not isinstance(h, str)
            or len(h) != 64
            or any(c not in "0123456789abcdef" for c in h)
            for h in history
        )
    ):
        raise ValueError("Invalid legacy lineage input")
    return encode(
        tuple(bytes.fromhex(h) for h in history), (), not history and history_complete
    )


def history(payload):
    return [value.hex() for value in parse(payload)[0]]


def summary(payload):
    datasets, families, complete = parse(payload)
    return {
        "schema": 1,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "datasets": len(datasets),
        "families": len(families),
        "dataset_root": hashlib.sha256(
            b"ugin-datasets-v1\0" + b"".join(datasets)
        ).hexdigest(),
        "family_root": hashlib.sha256(
            b"ugin-families-v1\0" + b"".join(families)
        ).hexdigest(),
        "families_complete": complete,
    }


def family_hash(family):
    if not isinstance(family, str) or not family or len(family.encode()) > 16384:
        raise ValueError("Invalid bounded dataset family identifier")
    return hashlib.sha256(b"ugin-family-v1\0" + family.encode()).digest()


def dataset_families(path):
    """Include every split: validation/sealed exposure also excludes audit reuse."""
    path = Path(path).resolve()
    known = set()
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        for (family,) in db.execute("SELECT family FROM samples"):
            known.add(family_hash(family))
            if len(known) > MAX_FAMILIES:
                raise ValueError("Dataset exceeds exact family-lineage budget")
    return known


def extend(payload, data):
    sources, known, complete = parse(payload)
    digest = file_digest(data)
    value = bytes.fromhex(digest)
    if value not in sources:
        sources = (*sources, value)
    families = set(known) | dataset_families(data)
    result = encode(sources, tuple(sorted(families)), complete)
    if file_digest(data) != digest:
        raise ValueError("Dataset changed while collecting lineage")
    return result


def from_datasets(paths, expected_history=None):
    """Owner-side bootstrap: every claimed dataset must actually be supplied."""
    paths = list(paths)
    if len(paths) > MAX_DATASETS:
        raise ValueError("Too many provenance source datasets")
    mapping = {file_digest(path): path for path in paths}
    order = list(mapping) if expected_history is None else list(expected_history)
    legacy(order, True)
    if set(order) != set(mapping):
        raise ValueError(
            "All matching ancestral datasets are required for lineage bootstrap"
        )
    result = empty()
    for digest in order:
        result = extend(result, mapping[digest])
    return result


def contains_family(payload, family):
    _, known, complete = parse(payload)
    if not complete:
        raise ValueError("Ancestral family closure is incomplete")
    value = family_hash(family)
    position = bisect_left(known, value)
    return position < len(known) and known[position] == value


def ensure_unseen(payload, families):
    _, known, complete = parse(payload)
    if not complete:
        raise ValueError("Ancestral family closure is incomplete")
    for family in families:
        value = family_hash(family)
        position = bisect_left(known, value)
        if position < len(known) and known[position] == value:
            raise ValueError("Audit family was disclosed in ancestral training data")


def attach(model, payload, history_complete=True):
    if type(history_complete) is not bool:
        raise ValueError("Invalid dataset-history completeness marker")
    parse(payload)
    model.training_lineage = payload
    model.training_history = history(payload)
    model.history_complete = history_complete


def model_payload(model):
    payload = getattr(model, "training_lineage", None)
    if payload is None:
        return legacy(
            getattr(model, "training_history", []),
            getattr(model, "history_complete", False),
        )
    if history(payload) != list(model.training_history):
        raise ValueError("Model history differs from its exact lineage")
    return payload


def verify_extension(candidate, data, initializer=None, prior_data=()):
    """Fixed verifier: candidate cannot choose or truncate its own ancestry.

    Initializer is supplied independently by the owner/coordinator. Legacy
    sources can be bootstrapped only from every matching original database.
    Returns fully verified provenance for the reviewed candidate.
    """
    if getattr(candidate, "history_complete", False) is not True:
        raise ValueError("Complete training dataset history is required")
    actual = model_payload(candidate)
    actual_history = history(actual)
    if initializer is not None:
        if getattr(initializer, "history_complete", False) is not True:
            raise ValueError("Trusted initializer has incomplete dataset history")
        parent = model_payload(initializer)
        legacy_bootstrap = not parse(parent)[2]
        if legacy_bootstrap:
            claimed = history(parent)
            sources = [
                path for path in [data, *prior_data] if file_digest(path) in claimed
            ]
            parent = from_datasets(sources, claimed)
        expected = extend(parent, data)
        # If a legacy initializer was reconstructed from original databases,
        # a legacy-derived candidate can be upgraded without inventing sources.
        if actual != expected:
            if (
                not legacy_bootstrap
                or parse(actual)[2]
                or actual_history != history(expected)
            ):
                raise ValueError(
                    "Candidate lineage differs from trusted initializer plus current dataset"
                )
            _, candidate_families, _ = parse(actual)
            if not set(candidate_families) <= set(parse(expected)[1]):
                raise ValueError("Candidate reports unrelated family evidence")
    else:
        expected = from_datasets([data, *prior_data], actual_history)
        if parse(actual)[2] and actual != expected:
            raise ValueError(
                "Candidate lineage differs from independently supplied source datasets"
            )
        if not set(parse(actual)[1]) <= set(parse(expected)[1]):
            raise ValueError("Candidate reports unrelated family evidence")
    attach(candidate, expected, True)
    return expected


def bootstrap_bundle(source, datasets, output):
    """Migrate a legacy bundle only when all claimed source DBs are available."""
    from .modelbundle import export_bundle, load_bundle

    fingerprint = file_digest(source)
    model, _ = load_bundle(source)
    if model.history_complete is not True:
        raise ValueError(
            "Unknown legacy ancestors cannot be reconstructed from a partial history"
        )
    payload = from_datasets(datasets, model.training_history)
    attach(model, payload, True)
    if file_digest(source) != fingerprint:
        raise ValueError("Source bundle changed during provenance migration")
    export_bundle(model, output, fingerprint)
    return summary(payload)


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    migration = sub.add_parser("bootstrap-bundle")
    migration.add_argument("--bundle", required=True)
    migration.add_argument("--data", action="append", required=True)
    migration.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(bootstrap_bundle(args.bundle, args.data, args.output), indent=2))


if __name__ == "__main__":
    main()

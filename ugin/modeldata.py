"""Disk-backed, family-separated, explicitly supplied research training data."""

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from pathlib import Path

BOS, EOS, PAD = 256, 257, 258


def prompt(question, domain):
    if question == "":
        return ""  # Plain-text pretraining: every text byte is a target.
    return f"Fach: {domain}\nDu: {question.strip()}\nUGIN: "


# Taught facts and finite fact tables: trained completely, never held out
# (a hash split would leave ~40% of a table untaught and its held-out rows
# unanswerable). The review asks them again from train as "recall";
# generalisation is tested on computable families of the other types.
RECALL_TYPES = frozenset(
    {
        "concept",
        "wissen",
        "add-table",
        "mul-table",
        "bool-table",
        "alphabet",
        "plural",
        "wahrscheinlichkeit-augensumme",
        "wahrscheinlichkeit-muenzen",
    }
)


# Decision 17: the core learns to recognise the subject of a question.
ROUTING, ROUTING_QUESTION = "Fachwahl", "Zu welchem Fach gehört: {}"
# Its own family type (answerable once shown in train) with the split of the
# quoted question's family: a held-out question is never shown in training.
ROUTE_PREFIX = "route:"


def family_type(family):
    return family.split(":", 1)[0]


def split_for(family):
    if family.startswith(ROUTE_PREFIX):  # recognising a question's subject: its split
        family = family[len(ROUTE_PREFIX):]
    if family_type(family) in RECALL_TYPES:
        return "train"
    value = (
        int(hashlib.sha256(("ugin-text-v2:" + family).encode()).hexdigest()[:8], 16)
        % 10
    )
    return "train" if value < 6 else ("validation" if value < 8 else "sealed")


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(source, destination, context):
    """Reject split leakage and overlong records; never silently truncate answers.

    JSONL must be explicitly supplied by the owner. Provenance/license are recorded
    declarations, not automatic truth, license or USD approval verification.
    """
    destination = Path(destination)
    if destination.exists() or type(context) is not int or context < 2:
        raise ValueError("Use a new destination and a valid context")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=destination.parent, suffix=".sqlite")
    os.close(fd)
    db = sqlite3.connect(name)
    counts = {s: 0 for s in ("train", "validation", "sealed")}
    try:
        db.executescript(
            "CREATE TABLE samples (split TEXT, idx INTEGER, domain TEXT, question TEXT, answer TEXT, family TEXT, provenance TEXT, license TEXT, PRIMARY KEY(split,idx)); CREATE TABLE questions (normalized TEXT PRIMARY KEY, family TEXT) WITHOUT ROWID; CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT);"
        )
        with open(source, encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                fields = {
                    "domain",
                    "question",
                    "answer",
                    "family",
                    "provenance",
                    "license",
                }
                if (
                    not isinstance(row, dict)
                    or set(row) != fields
                    or any(
                        not isinstance(v, str) or (k != "question" and not v.strip())
                        for k, v in row.items()
                    )
                ):
                    raise ValueError(f"Invalid record {line_no}")
                length = (
                    len(
                        (
                            prompt(row["question"], row["domain"]) + row["answer"]
                        ).encode()
                    )
                    + 1
                )
                if length > context:
                    raise ValueError(
                        f"Record {line_no} requires context {length}; configured {context}"
                    )
                normalized = re.sub(
                    r"\s+", " ", (row["question"] or row["answer"]).casefold()
                ).strip()
                prior = db.execute(
                    "SELECT family FROM questions WHERE normalized=?", (normalized,)
                ).fetchone()
                if prior and prior[0] != row["family"]:
                    raise ValueError(
                        f"Cross-family duplicate question at record {line_no}"
                    )
                if prior:
                    raise ValueError(
                        f"Duplicate/ambiguous question at record {line_no}"
                    )
                db.execute(
                    "INSERT INTO questions VALUES (?,?)", (normalized, row["family"])
                )
                split = split_for(row["family"])
                db.execute(
                    "INSERT INTO samples VALUES (?,?,?,?,?,?,?,?)",
                    (
                        split,
                        counts[split],
                        *(
                            row[k]
                            for k in (
                                "domain",
                                "question",
                                "answer",
                                "family",
                                "provenance",
                                "license",
                            )
                        ),
                    ),
                )
                counts[split] += 1
        if not all(counts.values()):
            raise ValueError("Need nonempty train, validation and sealed families")
        for key, value in {
            "schema": 1,
            "context": context,
            "counts": counts,
            "source_sha256": file_digest(source),
        }.items():
            db.execute("INSERT INTO metadata VALUES (?,?)", (key, json.dumps(value)))
        db.commit()
        db.close()
        # Exclusive final creation also prevents concurrent writers replacing a dataset.
        os.link(name, destination)
        return counts
    finally:
        db.close()
        Path(name).unlink(missing_ok=True)


class Dataset:
    def __init__(self, path, split, context):
        if split not in ("train", "validation", "sealed"):
            raise ValueError("Invalid split")
        self.path = Path(path).resolve()
        self.db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        metadata = {
            k: json.loads(v)
            for k, v in self.db.execute("SELECT key,value FROM metadata")
        }
        if metadata["schema"] != 1 or metadata["context"] > context:
            self.db.close()
            raise ValueError("Dataset format/context mismatch")
        self.split, self.context = split, context
        self.count = metadata["counts"][split]
        if self.count <= 0:
            raise ValueError("Empty split")

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        row = self.db.execute(
            "SELECT domain,question,answer,family FROM samples WHERE split=? AND idx=?",
            (self.split, int(index)),
        ).fetchone()
        if row is None:
            raise IndexError(index)
        domain, question, answer, family = row
        prefix = [BOS, *prompt(question, domain).encode()]
        tokens = prefix + list(answer.encode()) + [EOS]
        if len(tokens) - 1 > self.context:
            raise ValueError("Dataset record exceeds model context")
        labels = [-100] * (len(prefix) - 1) + tokens[len(prefix) :]
        return (
            tokens[:-1],
            labels,
            {
                "domain": domain,
                "question": question,
                "answer": answer,
                "family": family,
                "prefix": prefix,
            },
        )

    def close(self):
        self.db.close()


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def domain_indices(dataset, domain):
    """Every row of ``domain`` in the dataset's split, in order."""
    return [idx for (idx,) in dataset.db.execute(
        "SELECT idx FROM samples WHERE split=? AND domain=? ORDER BY idx", (dataset.split, domain))]


def balanced_indices(dataset, limit, types=None):
    """Fixed review rows chosen without model predictions: an equal quota per
    domain, round-robin over family types (prefix before ':'), then over
    families, so one large or many-answer type cannot crowd out the others."""
    groups: dict[str, dict[str, dict[str, list[int]]]] = {}
    for idx, domain, family in dataset.db.execute(
        "SELECT idx,domain,family FROM samples WHERE split=? ORDER BY idx",
        (dataset.split,),
    ):
        kind = family_type(family)
        if types is None or kind in types:
            groups.setdefault(domain, {}).setdefault(kind, {}).setdefault(
                family, []
            ).append(idx)
    if limit < len(groups):
        raise ValueError("Evaluation budget cannot cover every domain")
    result = []
    for position, domain in enumerate(sorted(groups)):
        quota = limit // len(groups) + int(position < limit % len(groups))
        buckets = []
        for kind in sorted(groups[domain], key=_sha):
            families = [v for _, v in sorted(groups[domain][kind].items(), key=lambda i: _sha(i[0]))]
            depth = max(map(len, families))
            buckets.append([v[r] for r in range(depth) for v in families if r < len(v)])
        count = 0
        for offset in range(max(map(len, buckets))):
            for bucket in buckets:
                if offset < len(bucket) and count < quota:
                    result.append(bucket[offset])
                    count += 1
    return result


def reachable_types(db):
    """Family types a perfect learner of the train split can answer when held
    out: computable skills shown in train. Recall types never leave train."""
    return {
        family_type(f)
        for (f,) in db.execute("SELECT DISTINCT family FROM samples WHERE split='train'")
    } - RECALL_TYPES


def strata(rows, failed, reachable=None):
    """Exact per family type and per domain for evaluated (domain, family, index)
    rows; ``failed`` holds the missed indices, ``reachable`` the answerable types."""
    types: dict[str, dict] = {}
    domains: dict[str, dict] = {}
    for domain, family, index in rows:
        kind, hit = family_type(family), int(index not in failed)
        ok = int(reachable is None or kind in reachable)
        t = types.setdefault(kind, {"examples": 0, "exact": 0, "reachable": bool(ok)})
        d = domains.setdefault(
            domain, {"examples": 0, "exact": 0, "reachable": 0, "reachable_exact": 0}
        )
        t["examples"] += 1
        t["exact"] += hit
        d["examples"] += 1
        d["exact"] += hit
        d["reachable"] += ok
        d["reachable_exact"] += hit * ok
    total = sum(d["examples"] for d in domains.values())
    share = sum(d["reachable"] for d in domains.values()) / total if total else 1.0
    return {"types": types, "domains": domains, "reachable_share": share}


def review_gate(report, domains, min_examples=8, threshold=0.8, side="candidate"):
    """Per-domain level decision from a lesson review: exact on reachable
    validation items (at least ``min_examples``) and, where a domain has
    taught facts, exact on their recall. ``side`` "baseline" judges the
    review's old model. Older reports without strata are judged on all their
    items."""
    found = report.get("strata" if side == "candidate" else "baseline_strata", {})
    validation = found.get("validation", {}).get("domains")
    if validation is None:
        validation = {
            d: {"reachable": m["examples"], "reachable_exact": m["exact"] or 0}
            for d, m in report[side]["domains"].items()
        }
    recall = found.get("recall", {}).get("domains", {})
    result = {}
    for name in domains:
        v, r = validation.get(name, {}), recall.get(name, {})
        n, k = v.get("reachable", 0), v.get("reachable_exact", 0)
        rn, rk = r.get("examples", 0), r.get("exact", 0)
        result[name] = {
            "reachable": n,
            "reachable_exact": k,
            "recall": rn,
            "recall_exact": rk,
            "passed": n >= max(1, min_examples)
            and k / n >= threshold
            and (rn == 0 or rk / rn >= threshold),
        }
    return {
        "passed": bool(result) and all(v["passed"] for v in result.values()),
        "domains": result,
    }


def review_score(report, side="candidate"):
    """Solved reachable review items (validation plus recall) of one side, for
    comparing a candidate with its baseline on the same fixed selection."""
    gate = review_gate(report, sorted(report[side]["domains"]), 0, 0.0, side)
    return sum(d["reachable_exact"] + d["recall_exact"] for d in gate["domains"].values())

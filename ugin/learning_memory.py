"""Record measured laboratory outcomes as claims, never as new permissions."""

import json
from pathlib import Path

from .knowledge import Knowledge
from .modeldata import file_digest
from .store import Store


def record_round(root, record):
    root = Path(root).resolve()
    report_path = (root / record["assessment"]).resolve()
    if not report_path.is_relative_to(root):
        raise ValueError("Assessment path escaped laboratory")
    report = json.loads(report_path.read_text())
    if report["review"] != record["review"] or report["passed"] != record["passed"]:
        raise ValueError("Assessment differs from committed round")
    source = "assessment-sha256:" + file_digest(report_path)
    subject = "Kandidat " + record["checkpoint_sha256"]
    payload = json.dumps(
        {
            "review": record["review"],
            "passed": record["passed"],
            "goal": record.get("goal"),
            "outcome": record.get("goal_outcome"),
        },
        sort_keys=True,
    )
    store = Store(root / "learning-memory.sqlite")
    try:
        knowledge = Knowledge(store)
        previous = knowledge.lookup(subject, "Laborprüfung")
        if any(
            c["source"] == source and c["value"] == payload for c in previous["claims"]
        ):
            return
        knowledge.add(subject, "Laborprüfung", payload, source)
    finally:
        store.db.close()

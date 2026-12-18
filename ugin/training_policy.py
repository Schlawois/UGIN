"""Geschützte, NumPy-/Modellcode-unabhängige Prüfung von Datensatzfreigaben.

USD darf veränderlichen OneBrain-Code niemals im eigenen Prozess importieren.
"""

import hashlib
import re
from pathlib import Path

from .common import Denied, digest, read_json


def validate_training_rows(rows):
    if not isinstance(rows, list) or not 2 <= len(rows) <= 100:
        raise Denied("Datensatz benötigt 2–100 Beispiele.")
    reference = Path(__file__).parent / "textseed" / "bootstrap-corpus.json"
    families = {}
    if reference.exists():
        for row in read_json(reference)["examples"]:
            question = re.sub(r"\s+", " ", row["question"].casefold()).strip()
            families[question] = row["family"]
    domain_splits: dict[str, set[str]] = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "domain",
            "question",
            "answer",
            "family",
            "provenance",
        }:
            raise Denied("Ungültiges Trainingsdatenschema.")
        if any(not isinstance(v, str) for v in row.values()):
            raise Denied("Alle Trainingsfelder müssen Text sein.")
        if not (
            1 <= len(row["domain"]) <= 80
            and 1 <= len(row["question"]) <= 4000
            and 1 <= len(row["answer"]) <= 8000
            and 1 <= len(row["family"]) <= 200
            and row["provenance"]
        ):
            raise Denied("Trainingsfeld überschreitet Größenlimits.")
        question = re.sub(r"\s+", " ", row["question"].casefold()).strip()
        if question in families and families[question] != row["family"]:
            raise Denied("Frage in widersprüchlichen Splitfamilien.")
        families[question] = row["family"]
        bucket = (
            int(
                hashlib.sha256(("ugin-text-v2:" + row["family"]).encode()).hexdigest()[
                    :8
                ],
                16,
            )
            % 10
        )
        domain_splits.setdefault(row["domain"], set()).add(
            "train" if bucket < 6 else ("validation" if bucket < 8 else "sealed")
        )
    if any(not {"train", "validation"} <= values for values in domain_splits.values()):
        raise Denied(
            "Jedes neue Lehrgebiet benötigt getrennte Trainings- und Prüffamilien."
        )
    return {"digest": digest(rows), "domains": sorted(domain_splits)}

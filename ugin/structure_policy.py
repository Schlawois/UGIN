"""Geschützte, modellcodeunabhängige Schemata für einmalige Strukturfreigaben."""

import re

from .common import Denied


def validate_structure(params):
    if not isinstance(params, dict) or set(params) != {
        "change",
        "base_sha256",
        "corpus_digest",
    }:
        raise Denied("Strukturfreigabe benötigt Änderung, Modellstand und Datenstand.")
    for key in ("base_sha256", "corpus_digest"):
        if not isinstance(params[key], str) or not re.fullmatch(
            r"[a-f0-9]{64}", params[key]
        ):
            raise Denied("Ungültiger Struktur-/Datenfingerabdruck.")
    change = params["change"]
    if not isinstance(change, dict):
        raise Denied("Konkrete Strukturänderung erforderlich.")
    if change.get("kind") in ("layer", "prune", "adapter"):
        if set(change) != {"kind", "domain"}:
            raise Denied("Nur eine Schicht oder ein benannter Adapter erlaubt.")
        if change["kind"] in ("layer", "prune") and change["domain"] is not None:
            raise Denied("Schichtänderung besitzt keinen Fachparameter.")
        if change["kind"] == "adapter" and not valid_name(change["domain"]):
            raise Denied("Gültiger Adaptername erforderlich.")
    elif change.get("kind") == "context":
        if (
            set(change) != {"kind", "context"}
            or type(change["context"]) is not int
            or not 16 <= change["context"] <= 1024
        ):
            raise Denied(
                "Kontextänderung benötigt genau 16–1024 Bytes, keine weiteren Rechte."
            )
    elif change.get("kind") == "domain_change":
        if set(change) != {"kind", "operation", "names", "target"}:
            raise Denied("Ungültige Fachstrukturparameter.")
        operation, names, target = (
            change["operation"],
            change["names"],
            change["target"],
        )
        if (
            operation not in ("merge", "split", "disable", "restore", "remove")
            or not isinstance(names, list)
            or not 1 <= len(names) <= 16
            or not all(valid_name(n) for n in names)
        ):
            raise Denied("Ungültige Fachstrukturänderung.")
        if operation == "merge" and not valid_name(target):
            raise Denied("Merge benötigt einen Zielnamen.")
        if operation == "split" and (
            not isinstance(target, list)
            or not 2 <= len(target) <= 16
            or not all(valid_name(n) for n in target)
        ):
            raise Denied("Split benötigt mehrere Zielnamen.")
        if operation in ("disable", "restore", "remove") and target is not None:
            raise Denied("Aktivierungsänderung benötigt kein Ziel.")
    else:
        raise Denied("Unbekannte Strukturänderung; keine pauschalen Rechte.")


def valid_name(name):
    return isinstance(name, str) and 1 <= len(name) <= 80 and name.strip() == name

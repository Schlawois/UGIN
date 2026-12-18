"""Enger root-eigener Wartungsworker nach USD-Einmalcodefreigabe.

Kein generischer Root-Exec-Endpunkt. Produktive Änderungen nur an benannten
Manifesten oder separat getesteten, weiterhin sandboxgebundenen Erweiterungen.
"""

import hashlib
import hmac
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from .common import Denied, atomic_write, canonical, read_json


def validate_manifest(kind, value, current):
    if (
        not isinstance(value, dict)
        or set(value) != set(current)
        or value.get("schema") != 1
    ):
        raise Denied("Manifest muss dem vorhandenen Schema entsprechen.")
    if (
        type(value.get("version")) is not int
        or value["version"] != current["version"] + 1
    ):
        raise Denied("Manifestversion muss genau um eins steigen.")
    if len(canonical(value)) > 12000:
        raise Denied("Manifest zu groß.")
    if kind == "core.update":
        if (
            not isinstance(value["identity"], str)
            or not isinstance(value["principles"], list)
            or not 1 <= len(value["principles"]) <= 16
        ):
            raise Denied("Ungültige Kerneigenschaften.")
        if any(
            not isinstance(v, str) or not 1 <= len(v) <= 1000
            for v in value["principles"]
        ):
            raise Denied("Ungültiger Kerntext.")
        for name in ("authority", "moral_objections"):
            if not isinstance(value[name], str) or not 1 <= len(value[name]) <= 2000:
                raise Denied("Ungültiger Kerntext.")
    else:
        if (
            "allow_autonomous_structure" in value
            and type(value["allow_autonomous_structure"]) is not bool
        ):
            raise Denied("Dauerhafte Strukturfreigabe erwartet booleschen Wert.")
        for name in (
            "public_research",
            "allow_model_promotion",
            "allow_generated_code",
        ):
            if type(value[name]) is not bool:
                raise Denied("Policy erwartet boolesche Berechtigungen.")
        for name in (
            "approval_seconds",
            "max_attempts",
            "max_message_bytes",
            "rate_per_minute",
            "max_transfer_bytes",
            "temperature_warn",
            "temperature_pause",
            "temperature_resume",
        ):
            if type(value[name]) is not int:
                raise Denied("Policy erwartet ganzzahlige Grenzwerte.")
        if not (
            30 <= value["approval_seconds"] <= 300
            and 1 <= value["max_attempts"] <= 3
            and value["max_message_bytes"] == 65536
            and 1 <= value["rate_per_minute"] <= 120
            and 1024 <= value["max_transfer_bytes"] <= 2 * 1024**2
            and 30
            <= value["temperature_resume"]
            < value["temperature_warn"]
            < value["temperature_pause"]
            <= 95
        ):
            raise Denied("Policy überschreitet feste Sicherheitsbudgets.")
        hosts = value["allowed_outbound_hosts"]
        if (
            not isinstance(hosts, list)
            or len(hosts) > 32
            or any(
                not isinstance(h, str)
                or not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,252}", h)
                for h in hosts
            )
        ):
            raise Denied("Ungültige ausgehende Zielhosts.")


def receipt_for(key, action, params, request_id, expires):
    return hmac.new(
        key,
        canonical(
            {
                "action": action,
                "params": params,
                "request": request_id,
                "expires": expires,
            }
        ),
        hashlib.sha256,
    ).hexdigest()


def apply_receipt(
    receipt,
    *,
    config=Path("/etc/ugin"),
    installation=Path(__file__).resolve().parent.parent,
    admin_state=Path("/var/lib/ugin-admin"),
    key_path=Path("/var/lib/ugin-usd/usd/approval.key"),
    require_root=True,
    service_stopper=None,
):
    if require_root and os.geteuid() != 0:
        raise Denied(
            "Wartungsworker benötigt die authentisierte Administratoridentität."
        )
    if (
        not isinstance(receipt, dict)
        or set(receipt)
        != {"status", "action", "params", "request", "receipt", "expires"}
        or receipt["status"] != "admin_worker_required"
    ):
        raise Denied("Ungültige Wartungsfreigabe.")
    key = Path(key_path).read_bytes()
    if len(key) != 32 or not hmac.compare_digest(
        receipt["receipt"],
        receipt_for(
            key,
            receipt["action"],
            receipt["params"],
            receipt["request"],
            receipt["expires"],
        ),
    ):
        raise Denied("Wartungsfreigabe manipuliert.")
    if (
        type(receipt["expires"]) not in (int, float)
        or not time.time() < receipt["expires"] <= time.time() + 65
    ):
        raise Denied("Wartungsfreigabe abgelaufen.")
    rid = receipt["request"]
    if not isinstance(rid, str) or not re.fullmatch("[a-f0-9]{32}", rid):
        raise Denied("Ungültige Wartungs-ID.")
    config, installation, admin_state = (
        Path(config),
        Path(installation),
        Path(admin_state),
    )
    admin_state.mkdir(mode=0o700, parents=True, exist_ok=True)
    consumed = admin_state / (rid + ".consumed")
    # O_EXCL schützt auch parallele root-Worker. Bei Absturz keine Wiederholung.
    fd = os.open(consumed, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    action, p = receipt["action"], receipt["params"]
    if action in ("core.update", "policy.update"):
        if set(p) != {"manifest", "expected_version"}:
            raise Denied("Ungültige Wartungsparameter.")
        path = config / ("core.json" if action == "core.update" else "policy.json")
        old = read_json(path)
        if old["version"] != p["expected_version"]:
            raise Denied("Manifest wurde seit dem Antrag verändert.")
        validate_manifest(action, p["manifest"], old)
        payload = canonical(p["manifest"])
    elif action == "code.install":
        if set(p) != {"source", "filename", "experiment", "sha256"} or not re.fullmatch(
            r"[a-z][a-z0-9_]{0,40}\.py", p["filename"]
        ):
            raise Denied("Ungültiger Erweiterungsname.")
        if (
            hashlib.sha256(p["source"].encode()).hexdigest() != p["sha256"]
            or len(p["source"].encode()) > 16000
        ):
            raise Denied("Erweiterung verändert oder zu groß.")
        compile(
            p["source"], "<approved-extension>", "exec"
        )  # Nur Syntax, keine Ausführung.
        path = installation / "extensions" / p["filename"]
        if path.exists():
            raise Denied(
                "Vorhandene Erweiterung wird nicht stillschweigend überschrieben."
            )
        payload = p["source"].encode()
    elif action == "code.update":
        from .release import UPDATABLE

        if (
            set(p) != {"module", "source", "experiment", "sha256", "old_sha256"}
            or p["module"] not in UPDATABLE
        ):
            raise Denied("Nicht erlaubter produktiver Modulpfad.")
        path = installation / "ugin" / (p["module"] + ".py")
        if (
            path.is_symlink()
            or not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != p["old_sha256"]
        ):
            raise Denied("Produktiver Ausgangscode verändert.")
        if (
            not isinstance(p["source"], str)
            or len(p["source"].encode()) > 48000
            or hashlib.sha256(p["source"].encode()).hexdigest() != p["sha256"]
        ):
            raise Denied("Modulkandidat verändert oder zu groß.")
        compile(p["source"], "<approved-onebrain-module>", "exec")
        payload = p["source"].encode()
    else:
        raise Denied("Wartungsoperation nicht erlaubt.")
    if service_stopper:
        service_stopper()
    elif require_root:
        subprocess.run(
            [
                "/usr/bin/systemctl",
                "stop",
                "ugin-brain.service",
                "ugin-usd.service",
                "ugin-suu.service",
            ],
            check=True,
            timeout=30,
        )
    backup = admin_state / (rid + ".backup.json")
    reference = read_json(config / "integrity.json")
    old_bytes = path.read_bytes() if path.exists() else None
    atomic_write(
        backup,
        canonical(
            {
                "path": str(path),
                "old_hex": old_bytes.hex() if old_bytes is not None else None,
                "integrity": reference,
                "at": time.time(),
                "action": action,
            }
        ),
    )
    atomic_write(path, payload, 0o644)
    result_path = config / "admin-results.json"
    results: dict[str, Any] = (
        read_json(result_path) if result_path.exists() else {"schema": 1, "results": []}
    )
    if results.get("schema") != 1 or not isinstance(results.get("results"), list):
        raise Denied(
            "Administratives Ergebnisjournal beschädigt; Dienste bleiben gestoppt."
        )
    results["results"] = (
        results["results"]
        + [
            {
                "request": rid,
                "action": action,
                "status": "applied",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "at": time.time(),
            }
        ]
    )[-128:]
    atomic_write(result_path, canonical(results), 0o644)
    # Referenzen bleiben im ausschließlich administrativ schreibbaren Bereich.
    from .security import build_manifest

    files = [Path(name) for name in reference["files"]]
    if path not in files:
        files.append(path)
    if result_path not in files:
        files.append(result_path)
    build_manifest(config, files)
    atomic_write(
        admin_state / (rid + ".result.json"),
        canonical(
            {
                "status": "applied",
                "action": action,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "at": time.time(),
                "services": "stopped",
            }
        ),
    )
    return {
        "status": "angewendet; Dienste bleiben bis zur manuellen Prüfung gestoppt",
        "path": str(path),
        "request": rid,
    }

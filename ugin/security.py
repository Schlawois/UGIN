"""USD: konkrete Operationen, keine generische Shell, getrennte Administratorfreigabe."""

import errno
import hashlib
import hmac
import json
import os
import pwd
import secrets
import socket
import sqlite3
import threading
import time
from pathlib import Path

from .common import Denied, atomic_write, canonical, digest, read_json, rpc


class ApprovalDB:
    def __init__(self, directory, ttl=300, clock=time.time, max_attempts=3):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        os.chmod(directory, 0o700)
        keypath = directory / "approval.key"
        if not keypath.exists():
            atomic_write(keypath, secrets.token_bytes(32))
        self.key = keypath.read_bytes()
        if len(self.key) != 32:
            raise Denied("Beschädigtes Freigabe-Secret.")
        self.clock, self.ttl = clock, min(ttl, 300)
        if type(max_attempts) is not int or not 1 <= max_attempts <= 3:
            raise Denied("Ungültige maximale Codeversuche.")
        self.max_attempts = max_attempts
        self.lock = threading.RLock()
        self.db = sqlite3.connect(
            directory / "approvals.sqlite",
            check_same_thread=False,
            isolation_level=None,
        )
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS requests(id TEXT PRIMARY KEY, owner INTEGER, action TEXT,
          params TEXT, digest TEXT, expires REAL, status TEXT, verifier TEXT,
          session TEXT, attempts INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, at REAL, request TEXT,
          actor INTEGER, event TEXT, previous TEXT, hash TEXT);
        CREATE TABLE IF NOT EXISTS structure_grants(request TEXT PRIMARY KEY, params TEXT,
          expires REAL, status TEXT);
        """)
        # Abgestürzte Ausführungen werden nie automatisch wiederholt.
        self.db.execute(
            "UPDATE requests SET status='unbekannt_nach_abbruch' WHERE status='executing'"
        )
        self.db.execute(
            "UPDATE requests SET status='abgebrochen_neustart',verifier=NULL WHERE status='challenged'"
        )

    def audit(self, request_id, actor, event):
        row = self.db.execute(
            "SELECT hash FROM audit ORDER BY id DESC LIMIT 1"
        ).fetchone()
        previous = row[0] if row else "0" * 64
        at = self.clock()
        record = [at, request_id, actor, event, previous]
        hashed = hmac.new(self.key, canonical(record), hashlib.sha256).hexdigest()
        self.db.execute(
            "INSERT INTO audit(at,request,actor,event,previous,hash) VALUES(?,?,?,?,?,?)",
            (*record, hashed),
        )
        latest = self.db.execute("SELECT max(id) FROM audit").fetchone()[0]
        if latest and latest % 1000 == 0:
            self.db.execute("DELETE FROM audit WHERE id<?", (latest - 50000,))
            self.db.execute(
                "DELETE FROM requests WHERE id IN (SELECT id FROM requests WHERE status NOT IN ('pending','challenged','executing') ORDER BY expires DESC LIMIT -1 OFFSET 1000)"
            )

    def create(self, owner, action, params):
        with self.lock:
            pending = self.db.execute(
                "SELECT count(*) FROM requests WHERE owner=? AND status IN ('pending','challenged') AND expires>?",
                (owner, self.clock()),
            ).fetchone()[0]
            if pending >= 8:
                raise Denied("Zu viele offene Freigaben.")
            rid = secrets.token_hex(16)
            self.db.execute(
                "INSERT INTO requests VALUES(?,?,?,?,?,?,?,NULL,NULL,0)",
                (
                    rid,
                    owner,
                    action,
                    canonical(params).decode(),
                    digest({"action": action, "params": params}),
                    self.clock() + self.ttl,
                    "pending",
                ),
            )
            self.audit(rid, owner, "beantragt:" + action)
            return rid

    def row(self, rid):
        self.db.row_factory = sqlite3.Row
        row = self.db.execute("SELECT * FROM requests WHERE id=?", (rid,)).fetchone()
        if not row:
            raise Denied("Unbekannter Antrag.")
        return dict(row)

    def list_pending(self):
        with self.lock:
            self.db.execute(
                "UPDATE requests SET status='abgelehnt_timeout',verifier=NULL WHERE status IN ('pending','challenged') AND expires<=?",
                (self.clock(),),
            )
            return [
                {
                    "id": r["id"],
                    "action": r["action"],
                    "params": json.loads(r["params"]),
                    "digest": r["digest"],
                    "expires": r["expires"],
                    "status": r["status"],
                }
                for r in self.db.execute(
                    "SELECT * FROM requests WHERE status IN ('pending','challenged')"
                ).fetchall()
            ]

    def challenge(self, rid, admin_uid, session):
        with self.lock:
            r = self.row(rid)
            if r["status"] != "pending" or self.clock() >= r["expires"]:
                raise Denied("Antrag abgelaufen oder nicht mehr offen.")
            code = "".join(secrets.choice("0123456789") for _ in range(10))
            verifier = self._verifier(rid, r["digest"], session, code)
            self.db.execute(
                "UPDATE requests SET status='challenged',verifier=?,session=? WHERE id=?",
                (verifier, session, rid),
            )
            self.audit(rid, admin_uid, "challenge_erstellt")
            return code

    def _verifier(self, rid, action_digest, session, code):
        return hmac.new(
            self.key, canonical([rid, action_digest, session, code]), hashlib.sha256
        ).hexdigest()

    def reject(self, rid, admin_uid):
        with self.lock:
            r = self.row(rid)
            if r["status"] not in ("pending", "challenged"):
                raise Denied("Antrag bereits abgeschlossen.")
            self.db.execute(
                "UPDATE requests SET status='abgelehnt',verifier=NULL WHERE id=?",
                (rid,),
            )
            self.audit(rid, admin_uid, "abgelehnt")

    def consume(self, rid, code, admin_uid, session, action_digest):
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                r = self.row(rid)
                if r["status"] != "challenged":
                    raise Denied("Code nicht gültig oder bereits verbraucht.")
                if self.clock() >= r["expires"]:
                    self.db.execute(
                        "UPDATE requests SET status='abgelehnt_timeout',verifier=NULL WHERE id=?",
                        (rid,),
                    )
                    raise Denied("Freigabe abgelaufen.")
                if not isinstance(code, str) or len(code) > 32:
                    code = ""
                valid = (
                    r["session"] == session
                    and r["digest"] == action_digest
                    and hmac.compare_digest(
                        r["verifier"] or "",
                        self._verifier(rid, action_digest, session, code),
                    )
                )
                if not valid:
                    attempts = r["attempts"] + 1
                    self.db.execute(
                        "UPDATE requests SET attempts=?,status=?,verifier=? WHERE id=?",
                        (
                            attempts,
                            "gesperrt"
                            if attempts >= self.max_attempts
                            else "challenged",
                            None if attempts >= self.max_attempts else r["verifier"],
                            rid,
                        ),
                    )
                    self.audit(rid, admin_uid, "code_abgewiesen")
                    raise Denied("Code, Sitzung oder Aktionsbindung ungültig.")
                self.db.execute(
                    "UPDATE requests SET status='executing',verifier=NULL WHERE id=?",
                    (rid,),
                )
                self.audit(rid, admin_uid, "einmalig_freigegeben")
                return r["action"], json.loads(r["params"])
            finally:
                # Versuchszähler/Verbrauch auch bei Ablehnung dauerhaft speichern.
                self.db.execute("COMMIT")

    def finish(self, rid, status):
        with self.lock:
            self.db.execute("UPDATE requests SET status=? WHERE id=?", (status, rid))
            self.audit(rid, 0, status)


class USD:
    def __init__(
        self,
        root,
        config,
        brain_uid,
        admin_uid,
        suu_socket,
        production=False,
        owner_uid=None,
        installation=None,
    ):
        self.root, self.config = Path(root), Path(config)
        self.policy = read_json(self.config / "policy.json")
        self.approvals = ApprovalDB(
            self.root / "usd",
            self.policy["approval_seconds"],
            max_attempts=self.policy["max_attempts"],
        )
        self.brain_uid, self.admin_uid = brain_uid, admin_uid
        self.owner_uid = brain_uid if owner_uid is None else owner_uid
        self.installation = Path(installation or "/opt/ugin-onebrain-0.2.0")
        self.brain_socket = (
            Path("/run/ugin-brain/api.sock") if production else self.root / "brain.sock"
        )
        self.suu_socket, self.production = suu_socket, production
        self.sessions, self.rates, self.seen = {}, {}, {}
        self.audit_fault = False
        from .research_capabilities import ResearchCapabilities

        self.research_capabilities = ResearchCapabilities()
        if production and (brain_uid == admin_uid or brain_uid in (0, os.getuid())):
            raise Denied("Produktionsbetrieb benötigt getrennte Dienstidentitäten.")
        if production and self.owner_uid in (brain_uid, admin_uid, os.getuid()):
            raise Denied("Besitzer-Frontend benötigt eine eigene OS-Identität.")

    def healthy(self):
        if self.audit_fault:
            raise Denied(
                "Sicherheitsaudit nicht schreibbar; sensible Aktionen gesperrt."
            )
        try:
            status = rpc(self.suu_socket, "health")
            if not status["integrity"]:
                raise Denied("SÜU meldet Integritätsfehler.")
            if self.production and not status.get("os_boundary"):
                raise Denied("SÜU ohne nachgewiesene OS-Grenze.")
            return status
        except (OSError, KeyError) as exc:
            raise Denied("SÜU nicht erreichbar; Aktion gesperrt.") from exc

    def validate_action(self, action, params):
        if action == "model.structure":
            from .structure_policy import validate_structure

            validate_structure(params)
        elif action in ("core.update", "policy.update"):
            from .maintenance import validate_manifest

            if set(params) != {"manifest", "expected_version"}:
                raise Denied("Vollständiges Manifest und Ausgangsversion erforderlich.")
            current = read_json(
                self.config
                / ("core.json" if action == "core.update" else "policy.json")
            )
            if params["expected_version"] != current["version"]:
                raise Denied("Ausgangsversion nicht mehr aktuell.")
            validate_manifest(action, params["manifest"], current)
        elif action == "code.update":
            from .release import UPDATABLE

            if (
                set(params)
                != {"module", "source", "experiment", "sha256", "old_sha256"}
                or params["module"] not in UPDATABLE
            ):
                raise Denied(
                    "Nur ausdrücklich benannte OneBrain-Module sind veränderlich."
                )
            experiment = self.experiment(params["experiment"])
            if (
                not experiment["report"]["passed"]
                or experiment.get("module") != params["module"]
                or params["source"] != experiment["source"]
                or params["sha256"] != experiment["report"]["source_sha256"]
                or params["old_sha256"] != experiment["report"]["old_sha256"]
            ):
                raise Denied(
                    "Codeänderung stimmt nicht mit geprüftem Kandidaten überein."
                )
            current = Path(__file__).parent / (params["module"] + ".py")
            if hashlib.sha256(current.read_bytes()).hexdigest() != params["old_sha256"]:
                raise Denied("Ausgangscode wurde nach dem Experiment verändert.")
        elif action == "code.install":
            import re

            if (
                set(params) != {"source", "filename", "experiment", "sha256"}
                or not isinstance(params["filename"], str)
                or not re.fullmatch(r"[a-z][a-z0-9_]{0,40}\.py", params["filename"])
            ):
                raise Denied("Ungültige Erweiterungsparameter.")
            experiment = self.experiment(params["experiment"])
            if (
                not experiment["report"]["passed"]
                or params["source"] != experiment["source"]
                or params["sha256"] != experiment["report"]["source_sha256"]
            ):
                raise Denied(
                    "Nur unveränderte erfolgreich geprüfte Programme können zur Installation beantragt werden."
                )
        elif action == "dataset.approve":
            if (
                set(params) != {"examples", "title"}
                or not isinstance(params["title"], str)
                or not 1 <= len(params["title"]) <= 120
            ):
                raise Denied("Datensatztitel und vollständige Beispiele erforderlich.")
            rows = params["examples"]
            if (
                not isinstance(rows, list)
                or not 2 <= len(rows) <= 100
                or len(canonical(rows)) > 24000
            ):
                raise Denied("Datensatzbudget: 2–100 Beispiele und maximal 24 KiB.")
            from .training_policy import validate_training_rows

            validate_training_rows(rows)
        elif action == "dataset.revoke":
            if set(params) != {"id"}:
                raise Denied("Datensatz-ID erforderlich.")
            self.dataset(params["id"])
        elif action in ("upload", "contact"):
            if set(params) != {"url", "content", "scope"}:
                raise Denied("URL, vollständiger Inhalt und Umfang erforderlich.")
            from .web import validate_url

            host, _, _ = validate_url(params["url"])
            if host not in self.policy["allowed_outbound_hosts"]:
                raise Denied("Zielhost nicht in der Administrator-Policy freigegeben.")
            if (
                not isinstance(params["content"], str)
                or len(params["content"].encode()) > 24000
            ):
                raise Denied("Ausgehender Inhalt zu groß oder ungültig.")
            if (
                not isinstance(params["scope"], str)
                or not 1 <= len(params["scope"]) <= 1000
            ):
                raise Denied("Gültiger Aktionsumfang erforderlich.")
        elif action == "download":
            if set(params) != {"url"}:
                raise Denied("Nur eine konkrete Download-URL erlaubt.")
            from .web import validate_url

            validate_url(params["url"])
        else:
            raise Denied("Operation nicht implementiert; keine pauschalen Freigaben.")

    def execute(self, action, params, rid):
        self.healthy()
        self.validate_action(action, params)
        if action == "model.structure":
            with self.approvals.lock:
                self.approvals.db.execute(
                    "DELETE FROM structure_grants WHERE expires<=? OR status IN ('consumed','cancelled')",
                    (self.approvals.clock(),),
                )
                self.approvals.db.execute(
                    "INSERT INTO structure_grants VALUES(?,?,?,'available')",
                    (rid, canonical(params).decode(), self.approvals.clock() + 300),
                )
                self.approvals.audit(rid, self.admin_uid, "structure_grant_created")
            return {
                "status": "Strukturexperiment einmalig freigegeben",
                "request": rid,
                "start_within_seconds": 300,
            }
        if action in ("core.update", "policy.update", "code.install", "code.update"):
            from .maintenance import receipt_for

            expires = time.time() + 60
            return {
                "status": "admin_worker_required",
                "action": action,
                "params": params,
                "request": rid,
                "expires": expires,
                "receipt": receipt_for(
                    self.approvals.key, action, params, rid, expires
                ),
            }
        if action == "dataset.approve":
            directory = self.root / "usd" / "datasets"
            directory.mkdir(mode=0o700, exist_ok=True)
            record = {
                "id": rid,
                "title": params["title"],
                "examples": params["examples"],
                "approval": {
                    "request": rid,
                    "digest": digest(params["examples"]),
                    "status": "admin_approved",
                },
                "at": time.time(),
                "status": "active",
            }
            atomic_write(directory / (rid + ".json"), canonical(record))
            notice = self.notify_dataset_change()
            return {
                "status": "Datensatz für Training freigegeben",
                "id": rid,
                "digest": record["approval"]["digest"],
                "notification": notice,
            }
        if action == "dataset.revoke":
            record = self.dataset(params["id"])
            record["status"] = "revoked"
            atomic_write(
                self.root / "usd" / "datasets" / (params["id"] + ".json"),
                canonical(record),
            )
            notice = self.notify_dataset_change()
            return {
                "status": "widerrufen",
                "id": params["id"],
                "notification": notice,
                "note": "Bereits gelernte Inhalte sind dadurch nicht aus Gewichten entfernt.",
            }
        from .web import request

        if action in ("upload", "contact"):
            response = request(
                params["url"],
                method="POST",
                body=params["content"].encode(),
                max_body=8192,
            )
            # Antwort ist untrusted und wird nicht als Befehl interpretiert.
            return {"status": response["status"], "request": rid}
        response = request(params["url"], max_body=self.policy["max_transfer_bytes"])
        payload = response["body"]
        quarantine = self.root / "usd" / "quarantine"
        quarantine.mkdir(mode=0o700, exist_ok=True)
        sha = hashlib.sha256(payload).hexdigest()
        atomic_write(quarantine / (rid + ".quarantine"), payload)
        from .fileguard import MAX_BYTES, assess

        analysis = assess(payload) if len(payload) <= MAX_BYTES else {
            "schema": 1, "decision": "retain_quarantine",
            "findings": ["analysis_size_budget"], "size": len(payload),
            "executed": False, "extracted": False,
        }
        atomic_write(quarantine / (rid + ".assessment.json"), canonical(analysis))
        return {
            "status": "quarantäne",
            "sha256": sha,
            "size": len(payload),
            "analysis": analysis,
            "assessment": "Nicht ausgeführt oder an OneBrain freigegeben. Heuristische Dateitriage; kein vollständiger Malware-Scanner.",
        }

    def dataset(self, dataset_id):
        if (
            not isinstance(dataset_id, str)
            or len(dataset_id) != 32
            or any(c not in "0123456789abcdef" for c in dataset_id)
        ):
            raise Denied("Ungültige Datensatz-ID.")
        path = self.root / "usd" / "datasets" / (dataset_id + ".json")
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 30000:
            raise Denied("Datensatz nicht verfügbar.")
        value = read_json(path)
        if value["approval"]["digest"] != digest(value["examples"]):
            raise Denied("Datensatz-Integritätsfehler.")
        return value

    def notify_dataset_change(self):
        try:
            return rpc(self.brain_socket, "datasets.changed", {})
        except (OSError, Denied):
            return {
                "delivered": False,
                "instruction": "OneBrain nicht benachrichtigt. Vor weiterem Training stoppen und freigegebene Daten aktualisieren; Erststart lädt sie neu.",
            }

    def describe_action(self, action, params):
        if action == "model.structure":
            return {
                "destination": "Ein Lernkandidat des benannten Modellstands",
                "effect": "Genau eine angezeigte Strukturänderung. Start binnen fünf Minuten nach Freigabe; Übernahme nur nach Leistungs-/Vergessensprüfung.",
                "excluded": "Keine Kern-, Sicherheits-, Netzwerk- oder Quellcoderechte.",
            }
        if action in ("upload", "contact"):
            return {
                "destination": params["url"],
                "method": "HTTPS POST",
                "outgoing_bytes": len(params["content"].encode()),
                "effect": "Der vollständig angezeigte Inhalt verlässt den Rechner. Nur dieser Antrag wird genehmigt.",
            }
        if action == "download":
            return {
                "source": params["url"],
                "destination": "USD-Quarantäne",
                "effect": "Keine Ausführung und keine automatische Datei-Freigabe.",
            }
        if action in ("core.update", "policy.update"):
            return {
                "destination": str(
                    self.config
                    / ("core.json" if action == "core.update" else "policy.json")
                ),
                "before_version": params["expected_version"],
                "after_version": params["manifest"]["version"],
                "effect": "Root-Wartungsworker stoppt OneBrain, USD und SÜU. Nach Update kein automatischer Neustart.",
            }
        if action == "code.install":
            return {
                "destination": str(
                    self.installation / "extensions" / params["filename"]
                ),
                "sha256": params["sha256"],
                "effect": "Root installiert exakt diese geprüfte Erweiterung; Nutzung bleibt sandboxgebunden. Dienste werden gestoppt.",
            }
        if action == "code.update":
            return {
                "destination": str(
                    self.installation / "ugin" / (params["module"] + ".py")
                ),
                "before_sha256": params["old_sha256"],
                "after_sha256": params["sha256"],
                "effect": "Produktiver OneBrain-Code wird geändert. Root-Wartungsworker stoppt alle drei Dienste, sichert alten Code und aktualisiert den Integritätsanker. Kein automatischer Neustart.",
                "limits": "Nur begrenzte API-Regression geprüft; Quellcode vor Freigabe vollständig prüfen. Sicherheitsmodule sind ausgeschlossen.",
            }
        if action == "dataset.approve":
            return {
                "examples": len(params["examples"]),
                "effect": "Diese Inhalte dürfen neuronales Training beeinflussen. Inhaltrichtigkeit muss vor Freigabe geprüft sein. Aktiver Lernlauf wird zum Datenwechsel gestoppt.",
            }
        return {
            "effect": "Datenwiderruf stoppt weitere Nutzung nach bestätigtem Datenwechsel; bereits Gelerntes bleibt in Gewichten."
        }

    def experiment(self, experiment_id):
        if (
            not isinstance(experiment_id, str)
            or len(experiment_id) != 32
            or any(c not in "0123456789abcdef" for c in experiment_id)
        ):
            raise Denied("Ungültige Experiment-ID.")
        path = self.root / "usd" / "experiments" / (experiment_id + ".json")
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 65536:
            raise Denied("Experiment nicht verfügbar.")
        record = read_json(path)
        if (
            hashlib.sha256(record["source"].encode()).hexdigest()
            != record["report"]["source_sha256"]
        ):
            raise Denied("Experiment verändert.")
        return record

    def handle(self, uid, msg):
        try:
            return self._handle(uid, msg)
        except Denied:
            try:
                correlation = hashlib.sha256(
                    str(msg.get("id", "")).encode()
                ).hexdigest()[:32]
                self.approvals.audit(correlation, uid, "blocked_api_request")
            except sqlite3.Error:
                self.audit_fault = True
            raise
        except sqlite3.Error as exc:
            self.audit_fault = True
            raise Denied(
                "Sicherheitsdatenbankfehler; sensible Aktionen gesperrt."
            ) from exc

    def _handle(self, uid, msg):
        if uid not in (self.brain_uid, self.admin_uid, self.owner_uid):
            raise Denied("OS-Identität nicht berechtigt.")
        op, p = msg["op"], msg["params"]
        if (
            uid == self.owner_uid
            and uid not in (self.brain_uid, self.admin_uid)
            and op not in ("health", "research.intent")
        ):
            raise Denied(
                "Besitzerkanal erlaubt hier nur Status und ausdrückliche öffentliche Rechercheaufträge."
            )
        minute = int(time.time() // 60)
        # Begrenzte replay-/Rate-Speicher; keine vom Modell behauptete Rolle.
        self.seen = {k: v for k, v in self.seen.items() if time.time() - v < 120}
        if (uid, msg["id"]) in self.seen:
            raise Denied("Wiederholte Request-ID.")
        self.seen[(uid, msg["id"])] = time.time()
        self.rates = {k: v for k, v in self.rates.items() if k[1] == minute}
        key = (uid, minute)
        self.rates[key] = self.rates.get(key, 0) + 1
        if self.rates[key] > self.policy["rate_per_minute"]:
            raise Denied("Anfragelimit erreicht.")
        if op.startswith("admin.") and uid != self.admin_uid:
            raise Denied("Nur unabhängiger Administratorkanal erlaubt.")
        if op == "health":
            if p:
                raise Denied("Keine Parameter erwartet.")
            try:
                suu = self.healthy()
                with self.approvals.lock:
                    pending_count = self.approvals.db.execute(
                        "SELECT count(*) FROM requests WHERE status IN ('pending','challenged') AND expires>?",
                        (self.approvals.clock(),),
                    ).fetchone()[0]
                    structure_count = self.approvals.db.execute(
                        "SELECT count(*) FROM structure_grants g JOIN requests r ON r.id=g.request WHERE g.status='available' AND g.expires>? AND r.status='ausgeführt'",
                        (self.approvals.clock(),),
                    ).fetchone()[0]
                return {
                    "usd": True,
                    "suu": True,
                    "integrity": True,
                    "pending_approvals": pending_count,
                    "available_structure_grants": structure_count,
                    "autonomous_structure": bool(
                        self.policy.get("allow_autonomous_structure", False)
                    ),
                    "os_boundary": self.production and suu["os_boundary"],
                    "mode": "system"
                    if self.production
                    else "ENTWICKLUNG – keine OS-Sicherheitsgrenze",
                }
            except Denied as exc:
                return {
                    "usd": True,
                    "suu": False,
                    "integrity": False,
                    "os_boundary": False,
                    "reason": str(exc),
                }
        if op == "request":
            if set(p) != {"action", "params"} or not isinstance(p["params"], dict):
                raise Denied("Ungültiger Antrag.")
            self.healthy()
            if p["action"] == "core.update" and uid != self.admin_uid:
                raise Denied(
                    "UGIN darf keine Änderung seines unveränderlichen Kerns beantragen."
                )
            self.validate_action(p["action"], p["params"])
            if p["action"] == "model.structure" and self.policy.get(
                "allow_autonomous_structure", False
            ):
                rid = "permanent:" + digest(p["params"])
                self.approvals.audit(rid, uid, "permanent_structure_proposal")
                return {
                    "request": rid,
                    "status": "dauerhaft erlaubter Strukturkandidat",
                    "persistent": True,
                }
            rid = self.approvals.create(uid, p["action"], p["params"])
            return {
                "request": rid,
                "status": "wartet auf Administrator",
                "expires_in": 300,
            }
        if op == "structure.cancel" and set(p) == {"request"}:
            if uid not in (self.brain_uid, self.admin_uid):
                raise Denied("Nur Antragsteller oder Administrator dürfen verwerfen.")
            if isinstance(p["request"], str) and p["request"].startswith("permanent:"):
                return {"cancelled": True}
            with self.approvals.lock:
                request = self.approvals.row(p["request"])
                if uid != self.admin_uid and request["owner"] != uid:
                    raise Denied("Fremder Strukturantrag.")
                if request["action"] != "model.structure":
                    raise Denied("Kein Strukturantrag.")
                self.approvals.db.execute(
                    "UPDATE structure_grants SET status='cancelled' WHERE request=? AND status='available'",
                    (p["request"],),
                )
                if request["status"] in ("pending", "challenged"):
                    self.approvals.reject(p["request"], uid)
                self.approvals.audit(p["request"], uid, "structure_cancelled")
            return {"cancelled": True}
        if op == "structure.consume" and set(p) == {"request", "proposal"}:
            from .structure_policy import validate_structure

            if uid != self.brain_uid:
                raise Denied("Strukturfreigabe nur für den OneBrain-Prozess.")
            self.healthy()
            validate_structure(p["proposal"])
            if isinstance(p["request"], str) and p["request"].startswith("permanent:"):
                if not self.policy.get("allow_autonomous_structure", False) or p[
                    "request"
                ] != "permanent:" + digest(p["proposal"]):
                    raise Denied(
                        "Dauerhafte Strukturfreigabe fehlt oder Vorschlag verändert."
                    )
                self.approvals.audit(
                    p["request"], uid, "permanent_structure_authorized"
                )
                return {"authorized": True, "request": p["request"], "persistent": True}
            with self.approvals.lock:
                self.approvals.db.execute("BEGIN IMMEDIATE")
                try:
                    row = self.approvals.db.execute(
                        "SELECT * FROM structure_grants WHERE request=?",
                        (p["request"],),
                    ).fetchone()
                    approved = self.approvals.row(p["request"])
                    if (
                        not row
                        or row["status"] != "available"
                        or not 0 < row["expires"] - self.approvals.clock() <= 300
                        or approved["status"] != "ausgeführt"
                        or approved["action"] != "model.structure"
                    ):
                        raise Denied(
                            "Keine gültige, unbenutzte Strukturfreigabe. Erst USD-Dialog abschließen."
                        )
                    if row["params"] != canonical(p["proposal"]).decode():
                        raise Denied(
                            "Modell, Daten oder Änderung weichen vom genehmigten Vorschlag ab."
                        )
                    self.approvals.db.execute(
                        "UPDATE structure_grants SET status='consumed' WHERE request=?",
                        (p["request"],),
                    )
                    self.approvals.audit(p["request"], uid, "structure_grant_consumed")
                finally:
                    self.approvals.db.execute("COMMIT")
            return {"authorized": True, "request": p["request"]}
        if op == "request.status":
            if set(p) != {"request"}:
                raise Denied("Request-ID erforderlich.")
            with self.approvals.lock:
                r = self.approvals.row(p["request"])
                if r["owner"] != uid and uid != self.admin_uid:
                    raise Denied("Fremder Antrag.")
                status = r["status"]
                if status == "admin_worker_pending" and self.production:
                    result_path = self.config / "admin-results.json"
                    if result_path.is_file():
                        st = result_path.stat()
                        if st.st_uid == 0 and not st.st_mode & 0o022:
                            result = read_json(result_path)
                            if any(
                                entry["request"] == p["request"]
                                and entry["status"] == "applied"
                                for entry in result["results"]
                            ):
                                status = "angewendet"
                if status in ("pending", "challenged") and time.time() >= r["expires"]:
                    status = "abgelehnt_timeout"
                return {"status": status, "expires": r["expires"]}
        if op == "research.intent" and set(p) == {"text"}:
            if (
                uid not in (self.owner_uid, self.admin_uid)
                or not self.policy["public_research"]
            ):
                raise Denied(
                    "Nur der unabhängige Besitzerkanal darf öffentliche Recherche beauftragen."
                )
            self.healthy()
            return {"ticket": self.research_capabilities.create(p["text"])}
        if op == "research.read":
            if set(p) != {"url", "ticket"} or not self.policy["public_research"]:
                raise Denied("Öffentliche Recherche nicht erlaubt.")
            self.healthy()
            self.research_capabilities.authorize(p["ticket"], p["url"])
            from .web import fetch

            source = fetch(p["url"])
            self.research_capabilities.add_links(p["ticket"], source)
            return source
        if op == "research.close" and set(p) == {"ticket"}:
            self.research_capabilities.close(p["ticket"])
            return {"closed": True}
        if op == "datasets.list" and not p:
            self.healthy()
            directory = self.root / "usd" / "datasets"
            records = []
            for path in sorted(directory.glob("*.json"))[:100]:
                record = self.dataset(path.stem)
                if record["status"] == "active":
                    records.append(
                        {
                            "id": record["id"],
                            "title": record["title"],
                            "digest": record["approval"]["digest"],
                        }
                    )
            return records
        if op == "datasets.get" and set(p) == {"id"}:
            self.healthy()
            record = self.dataset(p["id"])
            if record["status"] != "active":
                raise Denied("Datensatz widerrufen.")
            return record
        if op == "security.lab" and not p:
            self.healthy()
            from .defender import Defender
            from .probes import run_probes

            report = run_probes()
            if report["status"] != "bestanden":
                raise Denied("Testlabor fehlgeschlagen; kein Schutzmodell übernehmen.")
            report["defender_experiment"] = Defender.experiment()
            from .neural_lab import run_neural_lab

            report["neural_lab"] = run_neural_lab()
            lab_directory = self.root / "usd" / "security-labs"
            lab_directory.mkdir(mode=0o700, exist_ok=True)
            atomic_write(
                lab_directory / (secrets.token_hex(16) + ".json"), canonical(report)
            )
            for old in sorted(
                lab_directory.glob("*.json"), key=lambda p: p.stat().st_mtime
            )[:-20]:
                old.unlink()
            self.approvals.audit("security-lab", uid, "isolierte_testinstanzen_geprüft")
            return report
        if op == "experiment.run" and set(p) == {"source", "ticket"}:
            self.healthy()
            if not self.policy["allow_generated_code"]:
                raise Denied("Isolierte Codeexperimente laut Policy nicht erlaubt.")
            from .experiments import program_experiment

            report = program_experiment(p["source"], p["ticket"])
            eid = secrets.token_hex(16)
            directory = self.root / "usd" / "experiments"
            directory.mkdir(mode=0o700, exist_ok=True)
            atomic_write(
                directory / (eid + ".json"),
                canonical(
                    {
                        "source": p["source"],
                        "report": report,
                        "owner": uid,
                        "at": time.time(),
                    }
                ),
            )
            for old in sorted(
                directory.glob("*.json"), key=lambda p: p.stat().st_mtime
            )[:-40]:
                old.unlink()
            self.approvals.audit(eid, uid, "isoliertes_programm_geprüft")
            return {"experiment": eid, "report": report}
        if op == "module.experiment" and set(p) == {"source", "module"}:
            self.healthy()
            if not self.policy["allow_generated_code"]:
                raise Denied("Codeexperimente laut Policy nicht erlaubt.")
            from .release import module_experiment

            report = module_experiment(p["module"], p["source"])
            eid = secrets.token_hex(16)
            directory = self.root / "usd" / "experiments"
            directory.mkdir(mode=0o700, exist_ok=True)
            atomic_write(
                directory / (eid + ".json"),
                canonical(
                    {
                        "source": p["source"],
                        "module": p["module"],
                        "report": report,
                        "owner": uid,
                        "at": time.time(),
                    }
                ),
            )
            for old in sorted(
                directory.glob("*.json"), key=lambda p: p.stat().st_mtime
            )[:-40]:
                old.unlink()
            self.approvals.audit(eid, uid, "onebrain_quellcode_isoliert_geprüft")
            return {"experiment": eid, "report": report}
        if op == "extension.run" and set(p) == {"filename", "input"}:
            self.healthy()
            import re

            if (
                not self.policy["allow_generated_code"]
                or not isinstance(p["filename"], str)
                or not re.fullmatch(r"[a-z][a-z0-9_]{0,40}\.py", p["filename"])
            ):
                raise Denied("Erweiterung nicht erlaubt.")
            if len(canonical(p["input"])) > 4000:
                raise Denied("Erweiterungseingabe zu groß.")
            path = self.installation / "extensions" / p["filename"]
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 16000:
                raise Denied("Erweiterung nicht verfügbar.")
            reference = read_json(self.config / "integrity.json")
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if reference["files"].get(str(path.resolve())) != sha:
                raise Denied("Erweiterung nicht im geschützten Integritätsmanifest.")
            source = path.read_text()
            # Kein Import in den USD-/OneBrain-Prozess, auch nach Installation.
            from .tools import sandbox_python

            harness = (
                source
                + "\nimport json as _ugin_json\n_ugin_value=_ugin_json.loads("
                + repr(canonical(p["input"]).decode())
                + ")\nprint(_ugin_json.dumps(solve(_ugin_value)))\n"
            )
            outcome = sandbox_python(harness, allowed=True)
            if outcome["returncode"] or len(outcome["stdout"]) > 24000:
                raise Denied("Erweiterung fehlgeschlagen oder Ausgabelimit erreicht.")
            try:
                value = json.loads(outcome["stdout"])
            except (ValueError, RecursionError) as exc:
                raise Denied("Erweiterung lieferte kein gültiges JSON.") from exc
            return {
                "output": value,
                "source_sha256": sha,
                "execution": "OS-Sandbox; kein produktiver Host-Import",
            }
        if op == "admin.open":
            if p:
                raise Denied("Keine Parameter erwartet.")
            session = secrets.token_hex(24)
            self.sessions = {
                s: exp for s, exp in self.sessions.items() if exp > time.time()
            }
            self.sessions[session] = time.time() + 600
            return {"session": session}
        if op.startswith("admin."):
            session = p.get("session")
            if self.sessions.get(session, 0) <= time.time():
                raise Denied("Administratorsitzung abgelaufen.")
            if op == "admin.pending" and set(p) == {"session"}:
                pending = self.approvals.list_pending()
                for request in pending:
                    request["effects"] = self.describe_action(
                        request["action"], request["params"]
                    )
                return pending
            if op == "admin.challenge" and set(p) == {"session", "request"}:
                self.healthy()
                return {"code": self.approvals.challenge(p["request"], uid, session)}
            if op == "admin.reject" and set(p) == {"session", "request"}:
                self.approvals.reject(p["request"], uid)
                return {"status": "abgelehnt"}
            if op == "admin.confirm" and set(p) == {
                "session",
                "request",
                "code",
                "digest",
            }:
                self.healthy()
                action, params = self.approvals.consume(
                    p["request"], p["code"], uid, session, p["digest"]
                )
                try:
                    result = self.execute(action, params, p["request"])
                except Exception:
                    self.approvals.finish(
                        p["request"], "fehlgeschlagen_nicht_wiederholen"
                    )
                    raise Denied(
                        "Aktion fehlgeschlagen; nicht automatisch wiederholt. Diagnose beim Administrator."
                    )
                self.approvals.finish(
                    p["request"],
                    "admin_worker_pending"
                    if result.get("status") == "admin_worker_required"
                    else "ausgeführt",
                )
                return result
        raise Denied("Unbekannte oder nicht berechtigte API-Operation.")


class IntegrityMonitor:
    def __init__(self, config, production=False):
        self.config, self.production = Path(config), production
        self.recent = []
        self.watch_error = None

    def watch(self, stop, state, interval=3):
        state = Path(state)
        previous = None
        while not stop.is_set():
            try:
                state.mkdir(parents=True, exist_ok=True)
                result = self.check()
                signature = (
                    result["integrity"],
                    tuple(result["failures"]),
                    result["os_boundary"],
                )
                atomic_write(state / "last-check.json", canonical(result))
                if signature != previous:
                    event = {
                        "at": time.time(),
                        "integrity": result["integrity"],
                        "failures": result["failures"],
                        "severity": "INFO" if result["integrity"] else "KRITISCH",
                        "os_boundary": result["os_boundary"],
                    }
                    self.recent = (self.recent + [event])[-12:]
                    journal = state / "integrity-events.jsonl"
                    if journal.exists() and journal.stat().st_size > 262144:
                        os.replace(journal, state / "integrity-events.previous.jsonl")
                    with journal.open("ab") as stream:
                        stream.write(canonical(event) + b"\n")
                    previous = signature
            except OSError:
                self.watch_error = "Unabhängiges Integritätsjournal nicht schreibbar."
                return
            stop.wait(interval)

    def check(self):
        failures = []
        if self.watch_error:
            failures.append(self.watch_error)
        try:
            manifest = read_json(self.config / "integrity.json")
            for filename, expected in manifest["files"].items():
                path = Path(filename)
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
                if not hmac.compare_digest(actual, expected):
                    failures.append(path.name + ": Hashabweichung")
                if self.production:
                    for parent in (path, *path.parents):
                        stat = parent.stat()
                        if stat.st_uid != 0 or stat.st_mode & 0o022:
                            failures.append(
                                path.name + ": unsichere Eigentums-/Schreibrechte"
                            )
                            break
            if not manifest["files"]:
                failures.append("Leeres Integritätsmanifest")
            if self.production:
                st = (self.config / "integrity.json").stat()
                if st.st_uid != 0 or st.st_mode & 0o022:
                    failures.append("Unvertrauenswürdiges Referenzmanifest")
        except (OSError, ValueError, KeyError):
            failures.append("Integritätsmanifest fehlt oder beschädigt")
        boundary = (
            self.boundary_check()
            if self.production
            else {"verified": False, "mode": "development"}
        )
        return {
            "integrity": not failures,
            "failures": failures,
            "checked_at": time.time(),
            "os_boundary": self.production and not failures and boundary["verified"],
            "boundary_checks": boundary,
            "limits": "Keine Garantie bei kompromittiertem Host/Root; Entwicklungsmodus hat keine OS-Isolation.",
        }

    def boundary_check(self):
        try:
            uids = [
                pwd.getpwnam(name).pw_uid
                for name in ("ugin-brain", "ugin-usd", "ugin-suu")
            ]
            identities = (
                len(set(uids)) == 3 and 0 not in uids and os.geteuid() == uids[2]
            )
            status = Path("/proc/self/status").read_text()
            no_new_privs = "NoNewPrivs:\t1" in status
            network_denied = False
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM):
                    pass
            except OSError as exc:
                if exc.errno in (errno.EPERM, errno.EACCES, errno.EAFNOSUPPORT):
                    network_denied = True
                else:
                    raise
            readonly = not os.access(
                self.config / "core.json", os.W_OK
            ) and not os.access(self.config / "integrity.json", os.W_OK)
            verified = identities and no_new_privs and network_denied and readonly
            return {
                "verified": verified,
                "separate_accounts": identities,
                "no_new_privs": no_new_privs,
                "inet_socket_denied": network_denied,
                "protected_files_readonly": readonly,
                "limits": "Gezielte Laufzeitprüfungen; keine vollständige Sicherheitszertifizierung.",
            }
        except (OSError, KeyError):
            return {
                "verified": False,
                "reason": "Dienstkonten oder Laufzeitschutz nicht nachgewiesen",
            }

    def handle(self, uid, msg):
        if msg["params"]:
            raise Denied("SÜU bietet ausschließlich lesende Integritätsprüfung.")
        if msg["op"] == "health":
            return self.check()
        if msg["op"] == "alerts":
            return self.recent
        raise Denied("SÜU bietet ausschließlich health/alerts.")


def build_manifest(config, sources):
    paths = [Path(p).resolve() for p in sources]
    atomic_write(
        Path(config) / "integrity.json",
        canonical(
            {
                "schema": 1,
                "files": {
                    str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
                },
            }
        ),
        0o644,
    )

"""Integrierter OneBrain-Prozess; GUI bleibt ein separater Client."""

import os
import sqlite3
import threading
import time
from pathlib import Path

from .chat import Chat
from .common import Denied, read_json, rpc
from .learning import temperature
from .store import Store
from .textlearning import TextCheckpoints, TextLearner


class App:
    def __init__(
        self,
        root,
        usd_socket=None,
        owner_uid=None,
        config=None,
        use_seed=True,
        production=False,
        learning_home=None,
    ):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        config = Path(config) if config else Path(__file__).parent.parent / "config"
        self.core = read_json(config / "core.json")
        if (
            self.core.get("schema") != 1
            or not isinstance(self.core.get("version"), int)
            or not isinstance(self.core.get("principles"), list)
        ):
            raise Denied("Ungültiges Kernmanifest.")
        self.store = Store(self.root / "memory.sqlite")
        # v0.1-Zahlenmodell bleibt bei Migration unangetastet. Das aktive Modell
        # ist ausschließlich der gemeinsame Text-Transformer.
        self.checkpoints = TextCheckpoints(self.root / "text-checkpoints")
        brain, recovery = self.checkpoints.load()
        seed = Path(__file__).parent / "textseed"
        if (
            use_seed
            and recovery == "zufällige Anfangsgewichte"
            and (seed / "model.json").exists()
        ):
            import hashlib

            from .textbrain import TextBrain

            meta = read_json(seed / "model.json")
            payload = (seed / "model.npz").read_bytes()
            if hashlib.sha256(payload).hexdigest() != meta["sha256"]:
                raise Denied("Mitgeliefertes eigenes Modell beschädigt.")
            brain = TextBrain.decode(payload)
            self.checkpoints.save(brain, meta["metrics"])
            recovery = "Eigener Byte-Transformer aus zufälligem Start; eigene Lehrbeispiele und synthetische Aufgaben"
        self.learner = TextLearner(
            brain,
            self.checkpoints,
            self.store,
            self.root,
            limits=read_json(config / "policy.json"),
            structure_broker=(
                lambda operation, params: rpc(usd_socket, operation, params)
            )
            if usd_socket
            else None,
        )
        if recovery.startswith("Rollback"):
            self.learner.recovery_required = True
            self.learner.state = "error"
        self.store.event("startup", recovery)
        self.chat = Chat(self.learner, self.store, usd_socket)
        from .memorymanager import ComponentManager

        # Rebuildable components load and unload on demand. The small text
        # model stays loaded because the learner thread owns it; it is counted
        # in the budget (within the 50 % limit) and shown in the status.
        self.memory = ComponentManager(ram_fraction=0.1)
        self.memory.register_resident(
            "text-learner",
            lambda: [self.learner.brain.weights, self.learner.brain.m, self.learner.brain.v])
        self.chat.semantic_memory.attach(self.memory)
        from .supervisorctl import Supervisor

        # An initialized modern curriculum plan is authoritative for the GUI
        # training controls; otherwise the older in-process learner is used.
        self.supervisor = Supervisor.discover(learning_home)
        # Decision 15: with a curriculum plan the GUI's training buttons drive
        # the continuous run beside it (learning and self-improvement in turn,
        # budget extended by itself), the same as ./dauerbetrieb.sh.
        self.continuous_home = (
            Path(learning_home).resolve().parent / "continuous" if self.supervisor else None)
        import hashlib

        from .modelruntime import ModelRuntime

        self.model_runtime = ModelRuntime(config / "runtime", self.root / "model-inference",
                                          hashlib.sha256(self.learner.brain.encode()).hexdigest(), production)
        self.chat.model_runtime = self.model_runtime
        from .worldlab import WorldLab

        self.worldlab = WorldLab(self.learner)
        self.chat.worldlab = self.worldlab
        self.chat.core = self.core
        # Decision 14/16: the fact base is shared with the acquirer process,
        # the only one that reads the web; this process never does.
        from .acquirer import home_for
        from .factbase import FactBase, brain_path

        facts_path = brain_path(self.root)
        self.facts = None
        try:
            self.facts = FactBase(facts_path)
        except (OSError, sqlite3.Error, ValueError) as exc:
            self.store.event("warning", f"Wissensbasis nicht lesbar: {exc}")
        self.chat.facts = self.facts
        self.chat.learning_home = learning_home
        self.chat.acquirer_home = home_for(facts_path)
        self.owner_uid = os.getuid() if owner_uid is None else owner_uid
        self.usd_socket = usd_socket
        self.stop_event = threading.Event()
        self.jobs_lock = threading.Lock()
        self.jobs = {}
        self.dataset_refresh_required = False
        if production:
            import pwd

            self.trusted_usd_uid = pwd.getpwnam("ugin-usd").pw_uid
        else:
            self.trusted_usd_uid = os.getuid()
        if self.usd_socket:
            try:
                self.refresh_datasets()
            except (OSError, Denied):
                self.store.event(
                    "warning",
                    "Freigegebene Zusatzdaten nicht erreichbar; nur integrierter Korpus aktiv.",
                )

    def refresh_datasets(self):
        with self.worldlab.guard:
            if self.worldlab.busy:
                raise Denied("Weltlabor vor Datenänderung stoppen.")
            return self._refresh_datasets()

    def _refresh_datasets(self):
        from .corpus import START_DOMAINS

        if not self.usd_socket:
            raise Denied("Unabhängiger USD-Datenkanal nicht verbunden.")
        if self.learner.thread and self.learner.thread.is_alive():
            raise Denied(
                "Trainingsdaten erst nach Stopp des laufenden Experiments ändern."
            )
        corpus = self.learner.base_corpus()
        datasets = rpc(self.usd_socket, "datasets.list")
        for item in datasets:
            record = rpc(self.usd_socket, "datasets.get", {"id": item["id"]})
            if record["approval"]["digest"] != item["digest"]:
                raise Denied("Datensatz zwischen Liste und Abruf verändert.")
            corpus = corpus.merge_approved(record["examples"], record["approval"])
        self.learner.brain.corpus = corpus
        self.learner.experience.bind_corpus(corpus)
        self.dataset_refresh_required = False
        self.learner.last_measurement = None
        self.store.event(
            "datasets",
            {
                "approved_ids": [d["id"] for d in datasets],
                "examples": len(corpus.examples),
            },
        )
        return {
            "datasets": len(datasets),
            "examples": len(corpus.examples),
            "domain_proposals": corpus.domain_proposals(
                START_DOMAINS + list(self.learner.brain.adapters)
            ),
        }

    def submit_chat(self, message, research_ticket=None):
        import secrets

        if not isinstance(message, str) or not 1 <= len(message.strip()) <= 16000:
            raise Denied("Ungültige Nachricht.")
        with self.jobs_lock:
            if any(v["status"] == "running" for v in self.jobs.values()):
                raise Denied("UGIN beantwortet gerade eine andere Nachricht. Bitte gleich noch einmal senden.")
            self.jobs = {k: v for k, v in self.jobs.items() if v["status"] == "running"}
            jid = secrets.token_hex(12)
            self.jobs[jid] = {"status": "running"}

        def run():
            try:
                answer = self.chat.answer(message, research_ticket=research_ticket)
            except Exception as exc:
                self.learner.diagnose(exc)
                answer = "Aufgabe wegen eines Speicher-/Verarbeitungsfehlers beendet. Bitte Diagnose prüfen."
            with self.jobs_lock:
                self.jobs[jid] = {"status": "done", "answer": answer}

        threading.Thread(target=run, daemon=True).start()
        return {"job": jid}

    def status(self):
        import json

        with self.store.lock:
            events = self.store.db.execute(
                "SELECT kind,body FROM events WHERE kind IN ('learning','warning','startup','recoverable') ORDER BY id DESC LIMIT 16"
            ).fetchall()
            domains = self.store.db.execute(
                "SELECT name,status,substr(reason,1,200) FROM domains ORDER BY id DESC LIMIT 8"
            ).fetchall()
        compact_events = []
        for kind, body in events:
            if kind == "learning":
                value = json.loads(body)
                body = json.dumps(
                    {k: value.get(k) for k in ("state", "cycle", "goal", "detail")},
                    ensure_ascii=False,
                )
            compact_events.append((kind, body))
        safety = {
            "usd": False,
            "suu": False,
            "integrity": False,
            "os_boundary": False,
            "reason": "Nicht verbunden",
        }
        if self.usd_socket:
            try:
                safety = rpc(self.usd_socket, "health")
            except (OSError, Denied):
                safety["reason"] = "Dienst nicht erreichbar; sensible Aktionen gesperrt"
        supervisor = None
        if self.supervisor is not None:
            try:
                supervisor = self.supervisor.status()
            except (OSError, ValueError, KeyError) as exc:
                supervisor = {"backend": "modern-supervisor", "error": str(exc)[:300]}
        continuous = None
        if self.continuous_home is not None and (self.continuous_home / "state.json").is_file():
            from .continuous import ContinuousRun

            try:
                continuous = ContinuousRun(self.continuous_home).status()
            except (OSError, ValueError, KeyError) as exc:
                continuous = {"backend": "continuous", "error": str(exc)[:300]}
        effective, stored = self.learner.effective(), self.store.get_state("learning", {})
        problem = None
        if effective == "error":  # after a cut while saving nothing but the unfinished state tells of it
            problem = stored["detail"] if stored.get("state") == "error" else "Der letzte Lernstand wurde nicht fertig gespeichert. Das Lernen bleibt gesperrt, bis er geprüft ist."
        return {
            "chat_model": self.model_runtime.status(),
            "chat_busy": any(job["status"] == "running" for job in list(self.jobs.values())),
            "supervisor": supervisor,
            "continuous": continuous,
            "learning": {
                "state": self.learner.state,
                "effective": effective,
                "error": problem,
                "cycle": self.learner.cycle,
                "goal": self.learner.goal,
                "model": "byte-transformer",
                "steps": self.learner.brain.steps,
                "architecture": self.learner.brain.evaluate()["architecture"],
                "structure_pending": self.learner.structure_request,
            },
            "events": compact_events,
            "domains": domains,
            "temperature": temperature(),
            "safety": safety,
            "suggestion": self.suggestion(),
            "practice": self.learner.experience.summary(),
            "worldlab": self.worldlab.status(),
            "pid": os.getpid(),
            "resource": self.resources(),
            "memory": self.memory_status(),
        }

    IDLE_UNLOAD_SECONDS = 300

    def memory_status(self):
        self.memory.release_idle(self.IDLE_UNLOAD_SECONDS)
        value = self.memory.status()
        return {
            "budget_mb": round(value["ram_budget"] / 1024**2, 1),
            "resident_mb": round(value["resident"]["cpu"] / 1024**2, 2),
            "loaded": sorted(k for k, v in value["components"].items() if v["loaded"]),
        }

    @staticmethod
    def resources():
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        return {
            "max_rss_mb": round(usage.ru_maxrss / 1024, 1),
            "cpu_seconds": round(usage.ru_utime + usage.ru_stime, 1),
        }

    DECLINE_SECONDS = 24 * 3600  # a declined subject is not offered again for a day

    def declined(self):
        now = time.time()
        return {d for d, at in self.store.get_state("declined_suggestions", {}).items() if now - at < self.DECLINE_SECONDS}

    def decline(self, domain):
        self.store.set_state("declined_suggestions", self.store.get_state("declined_suggestions", {}) | {domain: time.time()})

    def suggestion(self):
        if self.supervisor is not None:
            return self.curriculum_suggestion()
        value = self.learner.suggest()
        if self.learner.thread and self.learner.thread.is_alive():  # accepting only starts the learning, and it runs
            value["status"] = "angenommen"
        elif self.learner.recovery_required:  # accepting would be refused
            value["status"] = "gesperrt"
        elif value["domain"] in self.declined():
            value["status"] = "abgelehnt"
        return value

    def curriculum_suggestion(self):
        """The weakest subject of the latest curriculum review that is no
        learning wish yet, offered as one (decision 14: focus until mastered)."""
        from . import topics
        from .learningplan import read as read_plan

        home = self.supervisor.home
        empty = {"domain": "–", "test": "", "status": "keiner"}
        try:
            rounds = read_plan(home / "state.json").get("rounds", [])
            path = next((r["report"] for r in reversed(rounds) if r.get("report")), None)
            domains = read_json(home / path)["candidate"]["domains"] if path else {}
            wishes = topics.status(home)["wishes"]
        except (OSError, ValueError, KeyError, TypeError):
            return empty | {"reason": "Lehrplan-Prüfung gerade nicht lesbar."}
        active = next((w["name"] for w in wishes if w["status"] == "active"), None)
        note = f" Aktiver Lernwunsch: {active}." if active else ""
        if not domains:
            return empty | {"reason": "Noch keine geprüfte Lernrunde." + note}
        wished = {w["name"].casefold() for w in wishes}
        declined = self.declined()
        open_ = [d for d in domains if d.casefold() not in wished and d not in declined]
        if not open_:
            return empty | {"reason": "Alle Fächer sind Lernwünsche oder für heute abgelehnt."
                            + note}
        weakest = max(open_, key=lambda d: domains[d]["nll"])
        info = domains[weakest]
        return {
            "domain": weakest,
            "reason": (f"schwächstes Fach der letzten Prüfung: Validierungsverlust "
                       f"{info['nll']:.2f}, {info.get('exact', 0)} von "
                       f"{info.get('examples', 0)} exakt richtig." + note),
            "test": "Annehmen: wird Lernwunsch und ab der nächsten Lernrunde geübt, "
                    "bis es sitzt. Ablehnen: nächster Vorschlag.",
            "status": "vorgeschlagen",
        }

    def decide_suggestion(self, accept, domain=None):
        from . import topics

        suggestion = self.curriculum_suggestion()
        domain = domain or suggestion["domain"]
        if suggestion["status"] != "vorgeschlagen" or domain != suggestion["domain"]:
            return {"status": "veraltet",
                    "message": "Der Vorschlag hat sich gerade geändert; bitte neu entscheiden."}
        self.store.event("suggestion_decision", {"accepted": accept, "suggestion": suggestion})
        if not accept:
            self.decline(domain)
            return {"status": "abgelehnt",
                    "message": f"{domain} wird heute nicht mehr vorgeschlagen."}
        topics.wish(self.supervisor.home, domain)
        from .continuous import ContinuousRun

        run = ContinuousRun.discover(self.continuous_home)
        running = run is not None and run.running()
        return {"status": "angenommen",
                "message": f"{domain} ist jetzt Lernwunsch und wird ab der nächsten Lernrunde "
                           "geübt." + ("" if running else
                                       " Dafür „Dauertraining starten“ drücken.")}

    def control_supervisor(self, op):
        from . import continuous

        if op == "learning.pause":
            return continuous.pause_training(self.supervisor, continuous.ContinuousRun.discover(self.continuous_home))
        with self.worldlab.guard:
            if self.worldlab.busy:
                raise Denied("Weltlabor zuerst stoppen; keine parallelen Trainingsläufe.")
            if self.learner.thread and self.learner.thread.is_alive():
                raise Denied("Älterer Lerner läuft noch; zuerst stoppen.")
            continuous.initialize(self.continuous_home)
            return continuous.ContinuousRun(self.continuous_home).start()

    def handle(self, uid, msg):
        if (
            msg["op"] == "datasets.changed"
            and not msg["params"]
            and uid == self.trusted_usd_uid
        ):
            with self.learner.lock:
                self.learner.stop()
                self.dataset_refresh_required = True
                self.learner.experience.invalidate_references()
            self.store.event(
                "datasets_changed",
                "USD meldet Datenänderung; aktueller Lernlauf stoppt vor dem nächsten Datenimport.",
            )
            return {"delivered": True, "learning_stop_requested": True}
        if uid not in (self.owner_uid, os.getuid()):
            raise Denied("Nicht berechtigter GUI-Benutzer.")
        op, p = msg["op"], msg["params"]
        if self.supervisor is not None and op in (
            "learning.start",
            "learning.pause",
        ):
            return self.control_supervisor(op)
        if (
            self.supervisor is not None
            and op == "suggestion.decide"
            and set(p) in ({"accept"}, {"accept", "domain"})
            and type(p["accept"]) is bool
            and isinstance(p.get("domain", ""), str)
        ):
            return self.decide_suggestion(p["accept"], p.get("domain"))
        if self.model_runtime.configured and (
            op in ("learning.start", "learning.context", "learning.structure", "learning.curriculum", "worldlab.transfer")
            or (op == "suggestion.decide" and p.get("accept") is True)
        ):
            raise Denied("Das skalierbare Chatmodell ist aktiv. Training erfolgt über den Modelltrainer; Übernahme über die Besitzerregistrierung. Der alte Modellstand bleibt die gesicherte Referenz.")
        if op == "chat.submit" and set(p) in (
            {"message"},
            {"message", "research_ticket"},
        ):
            return self.submit_chat(p["message"], p.get("research_ticket"))
        if op == "chat.job" and set(p) == {"job"}:
            with self.jobs_lock:
                return self.jobs.get(p["job"], {"status": "unknown"})
        if op == "chat.history" and not p:
            return self.store.messages(40)
        if op == "status" and not p:
            return self.status()
        if op == "memory.status" and not p:
            return self.memory.status()
        if op == "memory.release" and not p:
            self.memory.unload_all()
            return self.memory.status()
        if op == "learning.start" and not p:
            with self.worldlab.guard:
                if self.worldlab.busy:
                    raise Denied(
                        "Weltlabor zuerst stoppen; keine parallelen Trainingsläufe."
                    )
                if self.dataset_refresh_required:
                    self.refresh_datasets()
                self.learner.start()
                return {"status": "gestartet"}
        if op == "learning.pause" and not p:
            self.learner.pause()
            return {"status": "Pause angefordert"}
        if op == "learning.stop" and not p:
            self.model_runtime.cancel_event.set()
            self.worldlab.stop()
            self.learner.stop()
            if self.supervisor is not None:
                from .continuous import ContinuousRun

                run = ContinuousRun.discover(self.continuous_home)
                if run is not None:
                    run.stop()
                self.supervisor.stop()
            return {"status": "Stopp angefordert"}
        if op == "learning.context" and set(p) == {"context"}:
            with self.worldlab.guard:
                if self.worldlab.busy:
                    raise Denied("Labor zuerst stoppen.")
                return self.learner.request_context(p["context"])
        if op == "learning.structure" and set(p) == {"kind", "domain"}:
            return self.learner.request_structure(p["kind"], p["domain"])
        if op == "datasets.refresh" and not p:
            if self.worldlab.busy:
                raise Denied("Weltlabor vor Datenänderung stoppen.")
            return self.refresh_datasets()
        if op == "worldlab.status" and not p:
            return self.worldlab.status()
        if op == "worldlab.configure":
            return self.worldlab.configure(p)
        if op == "switchlab.start" and not p:
            return self.worldlab.start_switch()
        if op == "worldlab.transfer" and not p:
            return self.worldlab.start_transfer()
        if op == "worldlab.start" and not p:
            return self.worldlab.start()
        if op == "worldlab.stop" and not p:
            self.worldlab.stop()
            return {"status": "Stopp angefordert"}
        if op == "worldlab.new" and set(p) <= {"seed"}:
            return self.worldlab.new_world(p.get("seed"))
        if op == "worldlab.action" and set(p) == {"action"}:
            return self.worldlab.act(p["action"])
        if op == "practice.list" and not p:
            return self.learner.experience.summary()
        if op == "practice.dataset" and not p:
            if not self.usd_socket:
                raise Denied("USD-Datenfreigabe nicht verbunden.")
            params = self.learner.experience.dataset(self.learner.brain.corpus)
            return rpc(
                self.usd_socket,
                "request",
                {"action": "dataset.approve", "params": params},
            )
        if op in ("experiment.run", "module.experiment"):
            if not self.usd_socket:
                raise Denied("USD-Codebroker nicht verbunden.")
            expected = (
                {"source", "module"}
                if op == "module.experiment"
                else {"source", "ticket"}
            )
            if set(p) != expected:
                raise Denied("Ungültiges Codeexperiment-Schema.")
            return rpc(self.usd_socket, op, p)
        if op == "learning.curriculum" and not p:
            return self.learner.expand_curriculum()
        if (
            op == "suggestion.decide"
            and set(p) in ({"accept"}, {"accept", "domain"})
            and type(p["accept"]) is bool
        ):
            suggestion = self.learner.suggest()
            self.store.event("suggestion_decision", {"accepted": p["accept"], "suggestion": suggestion})
            if p["accept"]:
                with self.worldlab.guard:
                    if self.worldlab.busy:
                        raise Denied("Weltlabor zuerst stoppen.")
                    self.learner.start()
            else:
                self.decline(suggestion["domain"])
            return {"status": "angenommen" if p["accept"] else "abgelehnt"}
        if op == "diagnostics" and not p:
            path = self.root / "diagnostics" / "errors.log"
            return {
                "text": path.read_text()[-20000:]
                if path.exists()
                else "Keine technischen Fehler protokolliert."
            }
        if op == "shutdown" and not p:
            self.learner.stop()
            self.stop_event.set()
            return {"status": "geordnetes Beenden angefordert"}
        raise Denied("Unbekannte App-Operation.")

    def close(self):
        self.model_runtime.cancel_event.set()
        self.worldlab.stop()
        if self.worldlab.thread:
            self.worldlab.thread.join(timeout=10)
        if self.worldlab.busy:
            return
        self.learner.stop()
        if self.learner.thread:
            self.learner.thread.join(timeout=10)
        if self.learner.thread and self.learner.thread.is_alive():
            return
        backups = self.root / "backups"
        backups.mkdir(exist_ok=True)
        try:
            stamp = str(time.time_ns())
            self.learner.experience.export()
            self.store.backup(backups / (stamp + ".sqlite"))
            for old in sorted(backups.glob("*.sqlite"))[:-3]:
                old.unlink()
        finally:
            if self.facts is not None:
                self.facts.close()
            self.store.close()

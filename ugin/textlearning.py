"""Text-Lernkreis, dynamische Fachadapter und kontrolliertes Strukturwachstum."""

import hashlib
import json

from .brain import Checkpoints
from .common import Denied, atomic_write, canonical, digest, read_json
from .corpus import START_DOMAINS, Corpus, builtin_corpus
from .learning import Learner
from .textbrain import TextBrain, prefix


class TextCheckpoints(Checkpoints):
    def _load(self, pointer):
        if pointer.get("schema") != 2:
            raise Denied("Unbekanntes Textcheckpoint-Schema.")
        sha = pointer.get("sha256", "")
        if (
            len(sha) != 64
            or any(c not in "0123456789abcdef" for c in sha)
            or pointer.get("file") != sha + ".npz"
        ):
            raise Denied("Ungültiger Textcheckpointpfad.")
        path = self.root / pointer["file"]
        if path.is_symlink() or path.stat().st_size > 32 * 1024**2:
            raise Denied("Unzulässige Textcheckpointdatei.")
        with path.open("rb") as stream:
            payload = stream.read(32 * 1024**2 + 1)
        if hashlib.sha256(payload).hexdigest() != sha:
            raise Denied("Textcheckpoint beschädigt.")
        return TextBrain.decode(payload)

    def save(self, brain, metrics):
        payload = brain.encode()
        sha = hashlib.sha256(payload).hexdigest()
        filename = sha + ".npz"
        atomic_write(self.root / filename, payload)
        previous = (
            read_json(self.root / "current.json")
            if (self.root / "current.json").exists()
            else None
        )
        pointer = {
            "schema": 2,
            "file": filename,
            "sha256": sha,
            "steps": brain.steps,
            "metrics": metrics,
        }
        if previous:
            atomic_write(self.root / "previous.json", canonical(previous))
        atomic_write(self.root / "current.json", canonical(pointer))
        keep = {filename, previous["file"] if previous else filename}
        for old in self.root.glob("*.npz"):
            if old.name not in keep:
                old.unlink()
        return pointer

    def load(self):
        if not (self.root / "current.json").exists():
            if list(self.root.glob("*.npz")) or (self.root / "previous.json").exists():
                raise Denied(
                    "Textcheckpointzeiger fehlt; Wiederherstellung erforderlich."
                )
            return TextBrain(), "zufällige Anfangsgewichte"
        return super().load()


def text_promotion_allowed(baseline, candidate, extra_domains=()):
    if baseline["corpus_digest"] != candidate["corpus_digest"]:
        return False
    compressed = candidate.get("parameters", 0) < baseline.get("parameters", 0)
    if not candidate["nll"] <= baseline["nll"] + (0.005 if compressed else -0.005):
        return False
    if candidate.get("accuracy", 0) < baseline.get("accuracy", 0) - 0.005:
        return False
    if candidate.get("exact_accuracy", 0) < baseline.get("exact_accuracy", 0):
        return False
    for domain, before in baseline["domain_details"].items():
        if domain in extra_domains:
            continue
        after = candidate["domain_details"].get(domain)
        if after is None or after["nll"] > before["nll"] * 1.08 + 0.02:
            return False
        if before.get("anchor_nll") is not None and (
            after.get("anchor_nll") is None
            or after["anchor_nll"] > before["anchor_nll"] * 1.08 + 0.02
        ):
            return False
    return True


def exact_audit(brain, split="validation", per_domain=2, should_stop=None):
    corpus = brain.corpus or builtin_corpus()
    results = []
    for domain in sorted({e.domain for e in corpus.select(split)}):
        for example in sorted(corpus.select(split, [domain]), key=lambda e: e.id)[
            :per_domain
        ]:
            if should_stop is not None and should_stop():
                raise Denied("Freie Antwortprüfung unterbrochen.")
            generation = {"should_stop": should_stop} if should_stop is not None else {}
            output = brain.generate(
                prefix(example.question, domain),
                domain,
                max_tokens=min(160, len(example.answer.encode()) + 12),
                **generation,
            )
            if should_stop is not None and should_stop():
                raise Denied("Freie Antwortprüfung nicht vollständig.")
            results.append(
                {
                    "id": example.id,
                    "domain": domain,
                    "question": example.question,
                    "expected": example.answer,
                    "actual": output,
                    "correct": output.strip() == example.answer.strip(),
                }
            )
    return {
        "metric": "Exakte freie Antwort ohne Rechner oder Retrieval",
        "split": split,
        "count": len(results),
        "accuracy": sum(r["correct"] for r in results) / max(1, len(results)),
        "tasks": results,
    }


class TextLearner(Learner):
    def __init__(self, *args, **kwargs):
        self.structure_broker = kwargs.pop("structure_broker", None)
        super().__init__(*args, **kwargs)
        self.allow_promotion = (kwargs.get("limits") or {}).get(
            "allow_model_promotion", True
        )
        self.brain.corpus = self.brain.corpus or builtin_corpus()
        from .experience import Experience

        self.experience = Experience(self.store, self.root)
        self.curriculum_level = self.store.get_state("curriculum_level", 0)
        if (
            type(self.curriculum_level) is not int
            or not 0 <= self.curriculum_level <= 8
        ):
            raise Denied("Beschädigter Curriculumzustand.")
        pointer_path = self.checkpoints.root / "current.json"
        if pointer_path.exists():
            saved_level = (
                read_json(pointer_path).get("metrics", {}).get("curriculum_level", 0)
            )
            if type(saved_level) is not int or not 0 <= saved_level <= 8:
                raise Denied("Ungültige Curriculum-Metadaten im Checkpoint.")
            self.curriculum_level = max(self.curriculum_level, saved_level)
        if self.curriculum_level:
            self.brain.corpus = self.base_corpus()
        self.last_measurement = None
        self.structure_request = self.store.get_state("structure_pending")
        if self.structure_request is not None:
            from .structure_policy import validate_structure

            if not isinstance(self.structure_request, dict) or set(
                self.structure_request
            ) != {"request", "proposal"}:
                raise Denied("Beschädigter gespeicherter Strukturantrag.")
            validate_structure(self.structure_request["proposal"])
        self.failures_without_progress = 0

    def base_corpus(self):
        from .curriculum import curriculum

        return curriculum(self.curriculum_level)

    def expand_curriculum(self, internal=False):
        if not internal and self.thread and self.thread.is_alive():
            raise Denied(
                "Curriculum erst nach Stopp des laufenden Experiments erweitern."
            )
        if self.curriculum_level >= 8:
            raise Denied("Aktuelles Curriculum-Ressourcenbudget erreicht.")
        from .curriculum import curriculum

        level = self.curriculum_level + 1
        expanded = Corpus(self.brain.corpus.examples + curriculum(level).examples)
        self.brain.corpus = expanded
        self.curriculum_level = level
        self.store.set_state("curriculum_level", level)
        self.store.event(
            "curriculum",
            {
                "level": level,
                "examples": len(expanded.examples),
                "source": "Exakte Referenzgeneratoren, keine ungeprüften Quellen",
            },
        )
        self.last_measurement = None
        return {"level": level, "examples": len(expanded.examples)}

    def suggest(self, metrics=None):
        metrics = metrics or self.last_measurement or self.brain.evaluate()
        failures = self.experience.failures()
        weakest = max(
            metrics["domain_details"],
            key=lambda name: (
                metrics["domain_details"][name]["nll"]
                + min(2.0, 0.25 * failures.get(name, 0))
            ),
        )
        detail = metrics["domain_details"][weakest]
        suggestions = self.brain.corpus.domain_proposals(
            START_DOMAINS + list(self.brain.adapters)
        )
        return {
            "domain": weakest,
            "reason": f"Antwort-Byteverlust {detail['nll']:.3f}; {failures.get(weakest, 0)} Nutzeraufgaben im letzten Versuch falsch. Priorität aus Verlust und offenen Übungen.",
            "benefit": "Vorhersage bisher ungesehener Textantworten verbessern; keine Intelligenzgarantie.",
            "test": "Validierungsverlust muss sinken, kein alter Fachverlust darf über die Vergessensgrenze steigen.",
            "status": "vorgeschlagen",
            "new_domains": suggestions,
        }

    def request_structure(self, kind, domain=None):
        if kind not in ("layer", "adapter", "prune"):
            raise Denied("Nur begrenztes Schicht-/Adapterexperiment erlaubt.")
        if self.thread and self.thread.is_alive():
            raise Denied(
                "Strukturexperiment erst nach Stopp des laufenden Trainings beantragen."
            )
        if kind == "adapter":
            if not isinstance(domain, str) or not 1 <= len(domain) <= 80:
                raise Denied("Gültiger Fachbereich erforderlich.")
            if not all(
                self.brain.corpus.select(split, [domain])
                for split in ("train", "validation")
            ):
                raise Denied(
                    "Fachadapter benötigt freigegebene Trainings- und getrennte Prüfbeispiele."
                )
        return self.submit_structure({"kind": kind, "domain": domain})

    def request_context(self, context):
        from .textbrain import Architecture

        if self.thread and self.thread.is_alive():
            raise Denied("Training vor Kontextänderung stoppen.")
        old = self.brain.arch
        Architecture(old.width, old.heads, old.layers, context).validate()
        if context <= old.context:
            raise Denied("Neuer Kontext muss größer als der aktuelle sein.")
        return self.submit_structure({"kind": "context", "context": context})

    def structure_proposal(self, change):
        return {
            "change": change,
            "base_sha256": hashlib.sha256(self.brain.encode()).hexdigest(),
            "corpus_digest": digest(
                {
                    split: self.brain.corpus.split_digest(split)
                    for split in ("train", "validation", "sealed")
                }
            ),
        }

    def submit_structure(self, change):
        from .structure_policy import validate_structure

        proposal = self.structure_proposal(change)
        validate_structure(proposal)
        if self.structure_broker is None:
            raise Denied(
                "Strukturänderung benötigt den unabhängigen USD-Freigabekanal."
            )
        result = self.structure_broker(
            "request", {"action": "model.structure", "params": proposal}
        )
        self.structure_request = {"request": result["request"], "proposal": proposal}
        self.store.set_state("structure_pending", self.structure_request)
        self.store.event("structure_request", self.structure_request)
        return {
            "status": result["status"],
            "request": result["request"],
            "persistent": result.get("persistent", False),
        }

    def consume_structure_permission(self):
        pending = self.structure_request
        if pending is None:
            return None
        if (
            self.structure_proposal(pending["proposal"]["change"])
            != pending["proposal"]
        ):
            raise Denied(
                "Modell oder Daten seit dem Antrag verändert; neuen Strukturantrag erstellen."
            )
        if self.structure_broker is None:
            raise Denied("Unabhängiger USD-Strukturkanal fehlt.")
        result = self.structure_broker("structure.consume", pending)
        if (
            result.get("authorized") is not True
            or result.get("request") != pending["request"]
        ):
            raise Denied("Keine passende unabhängige Strukturfreigabe.")
        self.structure_request = None
        self.store.set_state("structure_pending", None)
        self.store.event("structure_authorized", pending)
        return pending["proposal"]["change"]

    def cancel_structure(self):
        pending = self.structure_request
        if pending and self.structure_broker:
            self.structure_broker("structure.cancel", {"request": pending["request"]})
        self.structure_request = None
        self.store.set_state("structure_pending", None)
        self.store.event("structure_cancelled", pending)
        return {
            "status": "Strukturantrag verworfen; normales Gewichtstraining wieder möglich"
        }

    def request_domain_change(self, operation, names, target=None):
        from .domains import domain_candidate

        if self.thread and self.thread.is_alive():
            raise Denied("Fachstruktur erst nach Stopp des laufenden Trainings ändern.")
        domain_candidate(
            self.brain, operation, names, target
        )  # Vorab Schema/Integrität prüfen.
        return self.submit_structure(
            {
                "kind": "domain_change",
                "operation": operation,
                "names": names,
                "target": target,
            }
        )

    def sync_tasks(self):
        # Ausgeben der tatsächlichen generativen Prüfungen, niemals Loss als
        # "gelöste Aufgabe" ausgeben. Kein Export des versiegelten Audits.
        audit = exact_audit(self.brain, per_domain=1)
        rows = []
        for task in audit["tasks"]:
            key = "text:" + task["id"]
            status = "gelöst" if task["correct"] else "ungelöst"
            body = {
                **task,
                "model": "byte-transformer",
                "split": "validation",
                "metric": "exact_free_generation",
            }
            rows.append((key, json.dumps(body, ensure_ascii=False), status))
        with self.store.lock, self.store.db:
            self.store.db.executemany(
                "INSERT OR IGNORE INTO tasks(split,task_key,body) VALUES('validation',?,?)",
                [(r[0], r[1]) for r in rows],
            )
            self.store.db.executemany(
                "UPDATE tasks SET body=?,status=?,attempts=attempts+1 WHERE task_key=?",
                [(r[1], r[2], r[0]) for r in rows],
            )
            stored = self.store.db.execute(
                "SELECT split,body,status,attempts FROM tasks WHERE task_key LIKE 'text:%'"
            ).fetchall()
        atomic_write(
            self.root / "aufgaben.json",
            canonical(
                [
                    {
                        "split": r[0],
                        **json.loads(r[1]),
                        "status": r[2],
                        "attempts": r[3],
                    }
                    for r in stored
                ]
            ),
        )
        self.store.event(
            "exact_generation_audit",
            {"count": audit["count"], "accuracy": audit["accuracy"]},
        )

    def one_cycle(self, epochs=80):
        try:
            if self.structure_request is None and self.structure_broker:
                health = self.structure_broker("health", {})
                if health.get("autonomous_structure"):
                    suggestions = self.brain.corpus.domain_proposals(
                        START_DOMAINS + list(self.brain.adapters)
                    )
                    if suggestions:
                        self.submit_structure(
                            {"kind": "adapter", "domain": suggestions[0]["name"]}
                        )
                    elif (
                        self.failures_without_progress >= 2
                        and self.brain.arch.layers < 3
                    ):
                        self.submit_structure({"kind": "layer", "domain": None})
            structure_authorization = self.structure_request
            structure = self.consume_structure_permission()
        except (Denied, OSError) as exc:
            self.store.event("structure_waiting", str(exc))
            self.stop_event.set()
            self.transition(
                "stopped",
                "Keine Strukturänderung ohne unabhängige Freigabe; kein Kandidat trainiert.",
            )
            return False
        self.cycle += 1
        self.transition(
            "measuring", "Allgemeiner Textkern: getrennte Antwort-Byteprüfung"
        )
        baseline = self.brain.evaluate()
        baseline["exact_accuracy"] = exact_audit(self.brain, per_domain=1)["accuracy"]
        if (
            structure is None
            and baseline["exact_accuracy"] >= 0.8
            and min(baseline["domains"].values()) >= 0.9
            and self.curriculum_level < 8
        ):
            self.expand_curriculum(internal=True)
            baseline = self.brain.evaluate()
            baseline["exact_accuracy"] = exact_audit(self.brain, per_domain=1)[
                "accuracy"
            ]
        self.last_measurement = baseline
        self.transition("planning")
        suggestion = self.suggest(baseline)
        self.goal = suggestion["domain"]
        self.store.event("suggestion", suggestion)
        candidate = self.brain.clone()
        if structure:
            if structure["kind"] == "layer":
                candidate = candidate.grow(layers=1)
            elif structure["kind"] == "context":
                candidate = candidate.grow(layers=0, context=structure["context"])
            elif structure["kind"] == "prune":
                candidate = candidate.prune()
            elif structure["kind"] == "adapter":
                candidate.add_adapter(structure["domain"])
            else:
                from .domains import domain_candidate

                candidate = domain_candidate(
                    candidate,
                    structure["operation"],
                    structure["names"],
                    structure["target"],
                )
        else:
            proposals = suggestion["new_domains"]
            if proposals:
                self.store.event(
                    "structure_suggestion",
                    {
                        "kind": "adapter",
                        "domain": proposals[0]["name"],
                        "requires_usd_approval": True,
                    },
                )
            elif self.failures_without_progress >= 2 and candidate.arch.layers < 3:
                self.store.event(
                    "structure_suggestion",
                    {"kind": "layer", "requires_usd_approval": True},
                )
        self.transition(
            "preparing",
            "Geprüfte Textdaten; getrennte Familien; gemeinsame Gewichte und Optimizerzustand",
        )
        self.transition("training")
        train_domains, trainable = None, None
        if structure and structure.get("kind") == "adapter":
            name = structure["domain"]
            key = candidate.adapters[name]["key"]
            train_domains = [name]
            trainable = [key + "_a", key + "_b"]
        result = candidate.train(
            epochs=epochs,
            seed=self.cycle,
            should_stop=self.interrupted,
            progress=lambda e, loss: self.notify(
                "progress", {"update": e, "loss": loss}
            ),
            domains=train_domains,
            trainable=trainable,
            focus_domain=self.goal if train_domains is None else None,
        )
        if result["interrupted"] or self.stop_event.is_set():
            self.transition(
                "stopped",
                "Textkandidat verworfen; letzter gültiger Stand bleibt erhalten.",
            )
            return False
        self.transition("evaluating")
        measured = candidate.evaluate()
        measured["curriculum_level"] = self.curriculum_level
        measured["exact_accuracy"] = exact_audit(candidate, per_domain=1)["accuracy"]
        promote = self.allow_promotion and text_promotion_allowed(baseline, measured)
        report = {
            "model": "byte-transformer",
            "baseline": baseline,
            "candidate": measured,
            "training": result,
            "promoted": promote,
            "cycle": self.cycle,
            "structure": structure,
        }
        if promote:
            self.transition("committing")
            with self.lock:
                if self.stop_event.is_set():
                    self.transition(
                        "stopped", "Übernahme wegen Stopp/Datenänderung verworfen."
                    )
                    return False
                if structure_authorization and structure_authorization[
                    "request"
                ].startswith("permanent:"):
                    # Widerruf wirkt auch vor Übernahme eines laufenden Kandidaten.
                    try:
                        permission = self.structure_broker(
                            "structure.consume", structure_authorization
                        )
                        if permission.get("authorized") is not True:
                            raise Denied("Keine aktive Dauerfreigabe.")
                    except (Denied, OSError):
                        self.transition(
                            "stopped",
                            "Dauerfreigabe widerrufen oder USD nicht erreichbar; Strukturkandidat verworfen.",
                        )
                        return False
                removed = set(self.brain.adapters) - set(candidate.adapters)
                self.checkpoints.save(candidate, measured)
                self.brain = candidate
                for name in removed:
                    self.store.execute(
                        "UPDATE domains SET status='entfernt',revision=revision+1 WHERE name=?",
                        (name,),
                    )
            self.failures_without_progress = 0
            self.last_measurement = measured
            if structure:
                self.store.event(
                    "structure_promoted",
                    {**structure, "cycle": self.cycle, "version": self.cycle},
                )
                for name in candidate.adapters:
                    status = (
                        "deaktiviert"
                        if name in candidate.disabled_domains
                        else (
                            "verknüpft" if name in candidate.domain_routes else "aktiv"
                        )
                    )
                    parent = candidate.domain_routes.get(name, "OneBrain")
                    self.store.execute(
                        "INSERT INTO domains(name,status,parent,reason,revision) VALUES(?,?,?,?,1) ON CONFLICT(name) DO UPDATE SET status=excluded.status,parent=excluded.parent,revision=domains.revision+1",
                        (
                            name,
                            status,
                            parent,
                            "Unabhängig geprüftes Fachstruktur-Experiment",
                        ),
                    )
        else:
            self.failures_without_progress += 1
        self.last_metrics = report
        self.sync_tasks()
        self.experience.audit(self.brain, should_stop=self.interrupted)
        self.store.event("experiment", report)
        self.transition(
            "idle",
            "Textkandidat übernommen"
            if promote
            else "Textkandidat wegen fehlendem Fortschritt/Vergessen verworfen",
        )
        return True

    def transfer(self, updates=20):
        before = self.brain.evaluate()
        candidate = self.brain.clone()
        candidate.train(epochs=updates, domains=["Mathematik"])
        after = candidate.evaluate()
        return {
            "method": "Nur Mathematiktext trainiert, unabhängige Textantworten in Physik/Programmierung geprüft.",
            "physics_nll_delta": after["domain_details"]["Physik"]["nll"]
            - before["domain_details"]["Physik"]["nll"],
            "programming_nll_delta": after["domain_details"]["Programmierung"]["nll"]
            - before["domain_details"]["Programmierung"]["nll"],
            "promoted": False,
            "note": "Negativer Verlustunterschied bedeutet Verbesserung; kein garantierter Transfer.",
        }

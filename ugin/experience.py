"""Lokale Nutzeraufgaben, nachvollziehbare Versuche und geprüfter Lehrdatenweg.

Kein Modelltext wird zur Wahrheit erklärt. Übungserfolge sind keine unbekannte
Validierung; nur der unabhängige USD darf Zusatzdaten zum Training freigeben.
"""

import re
import time
from fractions import Fraction

from .common import Denied, atomic_write, canonical, digest
from .tools import calculate


def normalize(text):
    return re.sub(r"\s+", " ", text.casefold()).strip()


def teacher(question):
    expression = re.sub(r"(?i)^(?:was ist|berechne|rechne)\s+", "", question).strip(
        " ?!"
    )
    if re.fullmatch(r"[\d\s.,+*/×÷^%()=xX\-]+", expression or " "):
        try:
            return calculate(expression)
        except Denied:
            pass
    return None


class Experience:
    def __init__(self, store, root):
        self.store, self.root = store, root
        self.references_blocked = True
        with store.lock, store.db:
            store.db.executescript("""
            CREATE TABLE IF NOT EXISTS practice(
              id TEXT PRIMARY KEY, question TEXT NOT NULL, domain TEXT NOT NULL,
              answer TEXT, verifier TEXT NOT NULL, status TEXT NOT NULL,
              priority INTEGER NOT NULL, created REAL NOT NULL, updated REAL NOT NULL,
              revision INTEGER NOT NULL DEFAULT 1, archived INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS practice_attempts(
              id INTEGER PRIMARY KEY, problem TEXT REFERENCES practice(id), at REAL,
              output TEXT, expected TEXT, verifier TEXT, status TEXT, model_sha TEXT,
              model_steps INTEGER, reference_revision INTEGER);
            CREATE INDEX IF NOT EXISTS practice_attempt_problem ON practice_attempts(problem,id);
            """)
            if "proposed_answer" not in {
                row[1] for row in store.db.execute("PRAGMA table_info(practice)")
            }:
                store.db.execute("ALTER TABLE practice ADD COLUMN proposed_answer TEXT")
        self.invalidate_references()

    def invalidate_references(self):
        self.references_blocked = True
        self.store.execute(
            "UPDATE practice SET verifier='owner_proposal',status='unverified',revision=revision+1 WHERE verifier='approved_dataset'"
        )

    def bind_corpus(self, corpus):
        """Nur nach erneutem Laden der aktiven USD-Datensätze aufrufen."""
        self.references_blocked = False
        self.sync_references(corpus)

    def add(self, question, domain="Sprache", priority=1):
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 2000:
            raise Denied("Aufgabe benötigt 1–2000 Zeichen.")
        if (
            not isinstance(domain, str)
            or not 1 <= len(domain) <= 80
            or type(priority) is not int
            or not 1 <= priority <= 5
        ):
            raise Denied("Fach und Priorität 1–5 erforderlich.")
        if re.search(r"(?i)\b(einmalcode|sicherheitscode)\b", question) or re.fullmatch(
            r"\s*\d{8,10}\s*", question
        ):
            raise Denied("Mögliche Sicherheitscodes gehören nicht in die Lernakte.")
        question = question.strip()
        key = digest({"question": normalize(question)})[:24]
        answer = teacher(question)
        with self.store.lock, self.store.db:
            if (
                self.store.db.execute("SELECT count(*) FROM practice").fetchone()[0]
                >= 500
                and not self.store.db.execute(
                    "SELECT 1 FROM practice WHERE id=?", (key,)
                ).fetchone()
            ):
                raise Denied(
                    "Lernaktenbudget: höchstens 500 Aufgaben; vor Erweiterung Datenbestand prüfen."
                )
            self.store.db.execute(
                "INSERT OR IGNORE INTO practice(id,question,domain,answer,verifier,status,priority,created,updated) VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    key,
                    question,
                    domain,
                    answer,
                    "calculator" if answer is not None else "none",
                    "unverified",
                    priority,
                    time.time(),
                    time.time(),
                ),
            )
            self.store.db.execute(
                "UPDATE practice SET archived=0,priority=?,updated=? WHERE id=? AND archived=1",
                (priority, time.time(), key),
            )
        return self.get(key)

    def get(self, key):
        if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{24}", key):
            raise Denied("Ungültige Aufgabenkennung.")
        with self.store.lock:
            row = self.store.db.execute(
                "SELECT id,question,domain,answer,verifier,status,priority,revision,archived,proposed_answer FROM practice WHERE id=?",
                (key,),
            ).fetchone()
        if row is None:
            raise Denied("Unbekannte Aufgabe.")
        return dict(
            zip(
                (
                    "id",
                    "question",
                    "domain",
                    "answer",
                    "verifier",
                    "status",
                    "priority",
                    "revision",
                    "archived",
                    "proposed_answer",
                ),
                row,
            )
        )

    def reference(self, key, answer):
        if not isinstance(answer, str) or not 1 <= len(answer.strip()) <= 4000:
            raise Denied("Lehrantwort benötigt 1–4000 Zeichen.")
        item = self.get(key)
        if item["verifier"] == "calculator":
            if self.grade(item, answer) != "solved":
                raise Denied("Lehrantwort widerspricht der exakten Rechenreferenz.")
            return item
        self.store.execute(
            "UPDATE practice SET proposed_answer=?,verifier='owner_proposal',status='unverified',revision=revision+1,updated=? WHERE id=?",
            (answer.strip(), time.time(), key),
        )
        return self.get(key)

    def archive(self, key):
        self.get(key)
        self.store.execute(
            "UPDATE practice SET archived=1,updated=? WHERE id=?", (time.time(), key)
        )
        return {"archived": True}

    def summary(self, limit=10):
        if type(limit) is not int or not 1 <= limit <= 50:
            raise Denied("Listenbudget: 1–50 Aufgaben.")
        with self.store.lock:
            rows = self.store.db.execute(
                "SELECT id,substr(question,1,160),domain,status,verifier,priority FROM practice WHERE archived=0 ORDER BY priority DESC,updated ASC LIMIT ?",
                (limit,),
            ).fetchall()
            counts = dict(
                self.store.db.execute(
                    "SELECT status,count(*) FROM practice WHERE archived=0 GROUP BY status"
                ).fetchall()
            )
        return {
            "metric": "Bekannte Übungsaufgaben, kein unabhängiger Kompetenztest",
            "counts": counts,
            "tasks": [
                dict(
                    zip(
                        ("id", "question", "domain", "status", "verifier", "priority"),
                        row,
                    )
                )
                for row in rows
            ],
        }

    def failures(self):
        with self.store.lock:
            return dict(
                self.store.db.execute(
                    "SELECT domain,count(*) FROM practice WHERE archived=0 AND status='failed' AND verifier IN ('calculator','approved_dataset') GROUP BY domain"
                ).fetchall()
            )

    def sync_references(self, corpus):
        if self.references_blocked:
            return
        # Versiegelte Antworten dürfen nie in der normalen Lernakte erscheinen.
        references: dict[str, set[str]] = {}
        for example in corpus.examples:
            if example.status == "admin_validated" and example.split != "sealed":
                references.setdefault(normalize(example.question), set()).add(
                    example.answer
                )
        with self.store.lock, self.store.db:
            rows = self.store.db.execute(
                "SELECT id,question,answer,verifier,proposed_answer FROM practice"
            ).fetchall()
            for key, question, answer, verifier, proposed in rows:
                values = references.get(normalize(question), set())
                if verifier == "calculator":
                    continue
                if len(values) == 1:
                    approved = next(iter(values))
                    if proposed is not None and proposed != approved:
                        continue  # Neue Korrektur nicht durch die alte Quelle überschreiben.
                    if answer != approved or verifier != "approved_dataset":
                        self.store.db.execute(
                            "UPDATE practice SET answer=?,proposed_answer=NULL,verifier='approved_dataset',status='unverified',revision=revision+1 WHERE id=?",
                            (approved, key),
                        )
                elif verifier == "approved_dataset":
                    self.store.db.execute(
                        "UPDATE practice SET verifier='owner_proposal',status='unverified',revision=revision+1 WHERE id=?",
                        (key,),
                    )

    @staticmethod
    def grade(item, output):
        if item["verifier"] not in ("calculator", "approved_dataset"):
            return "unverified"
        if output.strip() == item["answer"].strip():
            return "solved"
        if item["verifier"] == "calculator":
            try:
                value = output.strip()
                correct = bool(
                    re.fullmatch(r"[+-]?\d{1,160}(?:/\d{1,160}|\.\d{1,160})?", value)
                ) and Fraction(value) == Fraction(item["answer"])
            except (ValueError, ZeroDivisionError):
                correct = output.strip() == item["answer"].strip()
        else:
            correct = output.strip() == item["answer"].strip()
        return "solved" if correct else "failed"

    def record(self, key, output, model_sha, model_steps):
        if not isinstance(output, str) or len(output.encode()) > 8000:
            raise Denied("Lösungsversuch überschreitet Textbudget.")
        if (
            not isinstance(model_sha, str)
            or not re.fullmatch(r"[a-f0-9]{64}", model_sha)
            or type(model_steps) is not int
            or model_steps < 0
        ):
            raise Denied("Ungültiger Modellnachweis.")
        with self.store.lock, self.store.db:
            item = self.get(key)
            status = self.grade(item, output)
            self.store.db.execute(
                "INSERT INTO practice_attempts(problem,at,output,expected,verifier,status,model_sha,model_steps,reference_revision) VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    key,
                    time.time(),
                    output,
                    item["answer"]
                    if item["verifier"] in ("calculator", "approved_dataset")
                    else None,
                    item["verifier"],
                    status,
                    model_sha,
                    model_steps,
                    item["revision"],
                ),
            )
            self.store.db.execute(
                "UPDATE practice SET status=?,updated=? WHERE id=?",
                (status, time.time(), key),
            )
            self.store.db.execute(
                "DELETE FROM practice_attempts WHERE problem=? AND id NOT IN (SELECT id FROM practice_attempts WHERE problem=? ORDER BY id DESC LIMIT 20)",
                (key, key),
            )
        return status

    def audit(self, brain, limit=4, should_stop=lambda: False):
        import hashlib

        from .textbrain import prefix

        if type(limit) is not int or not 1 <= limit <= 8:
            raise Denied("Maximal acht Aufgaben je Übungsprüfung.")
        self.sync_references(brain.corpus)
        with self.store.lock:
            ids = [
                row[0]
                for row in self.store.db.execute(
                    "SELECT id FROM practice WHERE archived=0 ORDER BY CASE status WHEN 'solved' THEN 1 ELSE 0 END,priority DESC,updated ASC LIMIT ?",
                    (limit,),
                ).fetchall()
            ]
        if not ids:
            return {
                "tested": 0,
                "results": [],
                "metric": "Bekannte Übungen ohne Werkzeughilfe",
            }
        sha = hashlib.sha256(brain.encode()).hexdigest()
        results = []
        for key in ids:
            if should_stop():
                break
            item = self.get(key)
            deadline = time.monotonic() + 3
            output = brain.generate(
                prefix(item["question"], item["domain"]),
                item["domain"],
                max_tokens=128,
                should_stop=lambda: time.monotonic() > deadline or should_stop(),
            )
            if time.monotonic() > deadline or should_stop():
                break  # Abgebrochene Ausgabe niemals als voller Lösungsversuch zählen.
            results.append(
                {"id": key, "status": self.record(key, output, sha, brain.steps)}
            )
        self.export()
        return {
            "tested": len(results),
            "results": results,
            "metric": "Bekannte Übungen ohne Werkzeughilfe, keine unabhängige Generalisierungsquote",
        }

    def dataset(self, corpus):
        from .training_policy import validate_training_rows

        with self.store.lock:
            rows = self.store.db.execute(
                "SELECT id,question,domain,COALESCE(proposed_answer,answer),verifier FROM practice WHERE archived=0 AND COALESCE(proposed_answer,answer) IS NOT NULL AND verifier IN ('calculator','owner_proposal') ORDER BY created LIMIT 100"
            ).fetchall()
        families = {normalize(e.question): (e.family, e.split) for e in corpus.examples}
        examples = []
        for key, question, domain, answer, verifier in rows:
            family, split = families.get(normalize(question), ("practice:" + key, None))
            if split == "sealed":
                continue
            current = {
                e.answer
                for e in corpus.examples
                if normalize(e.question) == normalize(question)
            }
            if current and current != {answer}:
                raise Denied(
                    "Lehrantwort widerspricht einem aktiven Datensatz. Alten Datensatz erst im USD widerrufen und Daten neu laden; die Korrektur bleibt gespeichert."
                )
            examples.append(
                {
                    "domain": domain,
                    "question": question,
                    "answer": answer,
                    "family": family,
                    "provenance": "Lernakte; exakter Rechner"
                    if verifier == "calculator"
                    else "Lernakte; vom Nutzer vorgeschlagene Lehrantwort, Administrator muss Richtigkeit prüfen",
                }
            )
        if len(canonical(examples)) > 24000:
            raise Denied(
                "Lehrdaten überschreiten 24 kB; Aufgaben archivieren oder Auswahl verkleinern."
            )
        validate_training_rows(examples)
        return {
            "title": "Geprüfte Lehrdaten aus der Nutzer-Lernakte",
            "examples": examples,
        }

    def export(self):
        with self.store.lock:
            rows = self.store.db.execute(
                "SELECT id,question,domain,answer,verifier,status,priority,revision,archived,proposed_answer FROM practice ORDER BY created"
            ).fetchall()
            tasks = []
            for row in rows:
                entry = dict(
                    zip(
                        (
                            "id",
                            "question",
                            "domain",
                            "answer",
                            "verifier",
                            "status",
                            "priority",
                            "revision",
                            "archived",
                            "proposed_answer",
                        ),
                        row,
                    )
                )
                attempts = self.store.db.execute(
                    "SELECT at,output,expected,verifier,status,model_sha,model_steps,reference_revision FROM practice_attempts WHERE problem=? ORDER BY id DESC LIMIT 20",
                    (row[0],),
                ).fetchall()
                entry["attempts"] = [
                    dict(
                        zip(
                            (
                                "at",
                                "output",
                                "expected",
                                "verifier",
                                "status",
                                "model_sha",
                                "model_steps",
                                "reference_revision",
                            ),
                            a,
                        )
                    )
                    for a in reversed(attempts)
                ]
                tasks.append(entry)
        atomic_write(
            self.root / "lernakte.json",
            canonical(
                {
                    "schema": 1,
                    "metric": "Bekannte Übungsaufgaben; keine unabhängige Evaluation",
                    "tasks": tasks,
                }
            ),
        )
        return {"tasks": len(tasks)}

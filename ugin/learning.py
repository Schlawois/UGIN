"""Unterbrechbarer Lernzustandsautomat, feste Trainings-/Validierungsgrenzen."""

import json
import threading
import traceback
from pathlib import Path

from .brain import DOMAINS, dataset, promotion_allowed
from .common import Denied, atomic_write, canonical
from .resourceguard import THERMAL_PAUSE_C, THERMAL_RESUME_C


def temperature():
    values = []
    for root, pattern in (
        (Path("/sys/class/hwmon"), "*/temp*_input"),
        (Path("/sys/class/thermal"), "thermal_zone*/temp"),
    ):
        for p in root.glob(pattern):
            try:
                value = float(p.read_text()) / 1000
                if 0 < value < 150:
                    values.append(value)
            except (OSError, ValueError):
                pass
    return max(values) if values else None


class Learner:
    STATES = {
        "idle",
        "measuring",
        "planning",
        "preparing",
        "training",
        "evaluating",
        "committing",
        "paused",
        "stopped",
        "error",
    }

    def __init__(
        self,
        brain,
        checkpoints,
        store,
        root,
        sensor=temperature,
        notify=lambda *_: None,
        limits=None,
    ):
        self.brain, self.checkpoints, self.store, self.root = (
            brain,
            checkpoints,
            store,
            Path(root),
        )
        self.sensor, self.notify = sensor, notify
        limits = limits or {}
        self.warn_temp = limits.get("temperature_warn", 80)
        self.pause_temp = limits.get("temperature_pause", THERMAL_PAUSE_C)
        self.resume_temp = limits.get("temperature_resume", THERMAL_RESUME_C)
        if not 30 <= self.resume_temp < self.warn_temp < self.pause_temp <= 95:
            raise Denied("Ungültige Temperaturschwellen.")
        self.hot_warned = False
        self.stop_event, self.pause_event = threading.Event(), threading.Event()
        self.thread, self.lock = None, threading.RLock()
        old = self.store.get_state("learning", {})
        self.cycle = old.get("cycle", 0)
        self.state, self.goal, self.last_metrics = "idle", "", old.get("metrics", {})
        self.thermal_paused = self.stalled = False  # stalled: it paused itself, three rounds brought nothing
        self.recovery_required = old.get("state") in ("error", "committing")
        if self.recovery_required:
            self.state = "error"
        if old.get("state") not in (None, "idle", "stopped"):
            self.store.event(
                "recovery",
                "Unterbrochenes Experiment verworfen; letzter valider Checkpoint geladen.",
            )

    def transition(self, state, detail=""):
        if state not in self.STATES:
            raise ValueError("Ungültiger Zustand")
        self.state = state
        value = {
            "state": state,
            "cycle": self.cycle,
            "goal": self.goal,
            "metrics": self.last_metrics,
            "detail": detail,
        }
        self.store.set_state("learning", value)
        self.store.event("learning", value)
        self.notify("learning", value)

    def effective(self):
        """What it does or was just told to do, in the words of the continuous run; ``state`` follows only with its next
        step and is "idle" between two rounds too."""
        if self.state == "error":
            return "error"
        if not (self.thread and self.thread.is_alive()):
            return "stopped"
        if self.stop_event.is_set():
            return "stopping"
        if self.pause_event.is_set():
            return "stalled" if self.stalled else "paused" if self.state == "paused" else "pausing"
        return "thermal_wait" if self.thermal_paused else "running"

    def suggest(self, metrics=None):
        metrics = metrics or self.brain.evaluate()
        weakest = min(metrics["domains"], key=metrics["domains"].get)
        score = metrics["domains"][weakest]
        return {
            "domain": weakest,
            "reason": f"Validierungsgenauigkeit {score:.1%}; niedrigster gemessener Fachwert.",
            "benefit": "Fehler bei neuen synthetischen Aufgaben reduzieren.",
            "test": "Getrennte Validierungsaufgaben; kein Fach darf mehr als 3 Prozentpunkte verlieren.",
            "status": "vorgeschlagen"
            if score < 0.98
            else "geringer Nutzen; neue geprüfte Aufgabenfamilie nötig",
        }

    def sync_tasks(self):
        # Persistente Übungs- und Fehlerakte; versiegelte Aufgaben werden NICHT ausgegeben.
        inserts, updates = [], []
        for split in ("train", "validation"):
            _, labels, rows = dataset(split)
            for row, expected in zip(rows, labels):
                key = ":".join(map(str, row))
                predicted = self.brain.predict(*row)["answer"]
                body = {
                    "domain": DOMAINS[row[0]],
                    "a": row[1],
                    "b": row[2],
                    "expected": int(expected),
                    "predicted": predicted,
                    "generator": 1,
                    "provenance": "synthetisch, deterministische Referenz",
                }
                inserts.append((split, key, json.dumps(body)))
                updates.append(
                    (
                        "gelöst" if predicted == expected else "ungelöst",
                        json.dumps(body),
                        key,
                    )
                )
        with self.store.lock, self.store.db:
            self.store.db.executemany(
                "INSERT OR IGNORE INTO tasks(split,task_key,body) VALUES(?,?,?)",
                inserts,
            )
            self.store.db.executemany(
                "UPDATE tasks SET status=?,attempts=attempts+1,body=? WHERE task_key=?",
                updates,
            )
            rows = self.store.db.execute(
                "SELECT split,body,status,attempts FROM tasks ORDER BY task_key"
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
                    for r in rows
                ]
            ),
        )

    def interrupted(self):
        if self.stop_event.is_set():
            return True
        temp = self.sensor()
        if temp is not None and temp >= self.warn_temp and not self.hot_warned:
            self.hot_warned = True
            self.store.event("warning", f"Temperaturwarnung: {temp:.1f} °C")
        if temp is not None and temp < self.resume_temp:
            self.hot_warned = False
        if temp is not None and temp >= self.pause_temp:
            self.thermal_paused = True
        if self.thermal_paused and temp is not None and temp < self.resume_temp:
            self.thermal_paused = False
        while (
            self.pause_event.is_set() or self.thermal_paused
        ) and not self.stop_event.is_set():
            if self.state != "paused":
                self.transition(
                    "paused",
                    "Temperaturgrenze" if self.thermal_paused else "Kein Fortschritt" if self.stalled else "Benutzerpause",
                )
            self.stop_event.wait(0.2)
            temp = self.sensor()
            if self.thermal_paused and temp is not None and temp < self.resume_temp:
                self.thermal_paused = False
        if not self.stop_event.is_set() and self.state == "paused":
            self.transition("training", "Fortgesetzt")
        return self.stop_event.is_set()

    def one_cycle(self, epochs=80):
        self.cycle += 1
        self.transition("measuring")
        baseline = self.brain.evaluate()
        self.transition("planning")
        suggestion = self.suggest(baseline)
        self.goal = suggestion["domain"]
        self.store.event("suggestion", suggestion)
        self.transition(
            "preparing",
            "Nur validierte synthetische Trainingsdaten; keine Webseiten-/Chatimporte.",
        )
        candidate = self.brain.clone()
        self.transition("training")
        result = candidate.train(
            epochs=epochs,
            seed=self.cycle,
            should_stop=self.interrupted,
            progress=lambda e, loss: self.notify(
                "progress", {"epoch": e, "loss": loss}
            ),
        )
        if result["interrupted"] or self.stop_event.is_set():
            self.transition(
                "stopped",
                "Kandidaten verworfen; letzter gültiger Stand bleibt erhalten.",
            )
            return False
        self.transition("evaluating")
        measured = candidate.evaluate()
        promote = promotion_allowed(baseline, measured)
        report = {
            "baseline": baseline,
            "candidate": measured,
            "training": result,
            "promoted": promote,
            "cycle": self.cycle,
        }
        if promote:
            self.transition("committing")
            # Erst dauerhaft schreiben, dann den gemeinsamen Inferenzstand austauschen.
            self.checkpoints.save(candidate, measured)
            with self.lock:
                self.brain = candidate
        self.last_metrics = report
        self.sync_tasks()
        self.store.event("experiment", report)
        self.transition(
            "idle",
            "Kandidat übernommen"
            if promote
            else "Kandidat verworfen: Fortschritts-/Vergessensgrenze nicht erfüllt",
        )
        return True

    def run(self, cycles=None, epochs=80):
        if self.recovery_required:
            raise Denied(
                "Integritätsprüfung/Wiederherstellung erforderlich; Training bleibt gesperrt."
            )
        count, errors = 0, 0
        if self.sensor() is None:
            self.store.event(
                "warning",
                "Kein Temperatursensor; keine Temperaturkontrolle. Ein BLAS-Thread, kleine Batches.",
            )
        while not self.stop_event.is_set() and (cycles is None or count < cycles):
            try:
                self.one_cycle(epochs)
                count += 1
                errors = 0
            except (Denied, OSError) as exc:
                self.recovery_required = True
                self.transition(
                    "error",
                    "Integritäts-/Speicherfehler; Administratorprüfung erforderlich.",
                )
                self.diagnose(exc)
                return
            except Exception as exc:
                errors += 1
                self.store.event(
                    "recoverable",
                    "Einzelnes Experiment fehlgeschlagen; Kandidat verworfen.",
                )
                self.diagnose(exc)
                count += 1
                if errors >= 3:
                    self.transition(
                        "error", "Drei wiederholte Fehler; Diagnose erforderlich."
                    )
                    return
            if cycles is None:
                # Kein endloses Volllasttraining bei Plateau: spätestens nach drei
                # erfolglosen Kandidaten pausieren und auf neue Aufgaben warten.
                if count >= 3 and not self.last_metrics.get("promoted", False) and not self.pause_event.is_set():
                    self.stalled = True
                    self.pause_event.set()
                if self.interrupted():
                    break
                self.stop_event.wait(2)
        self.transition("stopped" if self.stop_event.is_set() else "idle")

    def diagnose(self, exc):
        directory = self.root / "diagnostics"
        directory.mkdir(exist_ok=True)
        with (directory / "errors.log").open("a", encoding="utf-8") as log:
            traceback.print_exception(type(exc), exc, exc.__traceback__, file=log)

    def start(self):
        if self.recovery_required:
            raise Denied(
                "Integritätsprüfung/Wiederherstellung erforderlich; kein automatischer Neustart."
            )
        self.stalled = False
        if self.thread and self.thread.is_alive():
            self.pause_event.clear()
            return
        self.stop_event.clear()
        self.pause_event.clear()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def pause(self):
        self.pause_event.set()

    def stop(self):
        self.stop_event.set()
        self.pause_event.clear()

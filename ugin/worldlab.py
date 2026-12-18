"""Gemeinsames Lernlabor: Mini-Sprache, Weltmodell, Planung und Architekturtests.

Labortraining verändert ausschließlich Kandidatenkopien. Ein gesonderter,
explizit gestarteter Prüfweg kann Gewichte gleicher Struktur übernehmen. Der Weltprüfer ist algorithmisch getrennt,
aber kein zusätzlicher OS-Dienst; keine Sicherheit gegen manipulierten Hostcode.
"""

import hashlib
import re
import secrets
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .common import Denied, atomic_write, canonical, digest, read_json
from .corpus import Corpus
from .episodes import EpisodeMemory
from .planning import SearchLimits, search
from .skills import SkillBank
from .textbrain import BOS, TextBrain, encode, prefix
from .worldmodel import ObservationModel, constrained_prediction
from .worlds import (
    ACTIONS,
    describe,
    generate,
    step,
    success,
    suite,
    training_examples,
)


@dataclass(frozen=True)
class Settings:
    switch_bits: int = 4
    switch_min_bits: int = 3
    switch_max_bits: int = 8
    size: int = 3
    min_size: int = 3
    max_size: int = 8
    train_worlds: int = 8
    test_worlds: int = 3
    max_steps: int = 32
    updates: int = 20
    repeats: int = 1
    cycles: int = 1
    seconds: int = 60
    auto: bool = False
    auto_strategy: bool = False
    strategy_seconds: int = 10
    strategy_confirmations: int = 2
    from_zero: bool = False
    use_memory: bool = True
    use_skills: bool = True
    memory_support: int = 2
    skill_capacity: int = 64
    skill_families: int = 2
    preview_mode: str = "policy"
    plan_strategy: str = "beam"
    plan_depth: int = 3
    plan_width: int = 2
    plan_nodes: int = 24
    variants: tuple[str, ...] = ("policy", "lookahead", "layer")

    def validate(self):
        if (type(self.auto_strategy) is not bool
            or type(self.strategy_seconds) is not int or not 2 <= self.strategy_seconds <= 30
            or type(self.strategy_confirmations) is not int or not 1 <= self.strategy_confirmations <= 4):
            raise Denied("Strategieautomatik: boolesch, 2–30 Sekunden, 1–4 Bestätigungen.")
        if (any(type(v) is not int for v in (self.switch_bits, self.switch_min_bits, self.switch_max_bits))
            or not 3 <= self.switch_min_bits <= self.switch_bits <= self.switch_max_bits <= 8):
            raise Denied("Schaltweltgröße muss 3–8 sein.")
        if type(self.use_memory) is not bool or type(self.use_skills) is not bool:
            raise Denied("Gedächtnis-/Teilfähigkeitsregler müssen boolesch sein.")
        ObservationModel(self.memory_support)
        SkillBank(self.skill_capacity, self.skill_families)
        if self.preview_mode not in ("policy", "lookahead", "planner", "adaptive"):
            raise Denied("Unbekannter Vorschau-Planungsmodus.")
        SearchLimits(self.plan_depth, self.plan_width, self.plan_nodes, self.plan_strategy).validate()
        for name in (
            "size",
            "min_size",
            "max_size",
            "train_worlds",
            "test_worlds",
            "max_steps",
            "updates",
            "repeats",
            "cycles",
            "seconds",
        ):
            if type(getattr(self, name)) is not int:
                raise Denied("Weltlabor erwartet ganzzahlige Budgets.")
        if (
            not 3 <= self.min_size <= self.size <= self.max_size <= 12
            or not 2 <= self.train_worlds <= 32
            or not 2 <= self.test_worlds <= 12
            or not 4 <= self.max_steps <= 512
            or not 1 <= self.updates <= 200
            or not 1 <= self.repeats <= 3
            or not 1 <= self.cycles <= 10
            or not 5 <= self.seconds <= 60
        ):
            raise Denied(
                "Weltlabor überschreitet feste Größen-/Zeit-/Trainingsbudgets."
            )
        if (
            type(self.auto) is not bool
            or type(self.from_zero) is not bool
            or not isinstance(self.variants, tuple)
            or not self.variants
            or any(not isinstance(v, str) for v in self.variants)
            or len(set(self.variants)) != len(self.variants)
            or any(
                v not in ("policy", "lookahead", "planner", "adaptive", "layer")
                for v in self.variants
            )
        ):
            raise Denied("Ungültige Weltlabor-Varianten oder Automatik.")
        return self

    @classmethod
    def load(cls, value):
        if not isinstance(value, dict) or not set(value) <= set(
            cls.__dataclass_fields__
        ):
            raise Denied("Unbekannte Weltlabor-Einstellung.")
        value = dict(value)
        if "variants" in value:
            if not isinstance(value["variants"], (list, tuple)):
                raise Denied("Varianten müssen eine Liste sein.")
            value["variants"] = tuple(value["variants"])
        return cls(**value).validate()


def state_prediction(model, world, state, action, stop):
    question = describe(world, state) + " nach " + action + "?"
    prompt = prefix(question, "Forschung")
    if len(encode(prompt)) + 14 > model.arch.context:
        raise Denied("Weltvorhersage passt nicht in den Modellkontext.")
    raw = model.generate(prompt, "Forschung", max_tokens=12, should_stop=stop).strip()
    if not re.fullmatch(r"\d{1,3},[01],[01]", raw):
        return None
    result = tuple(map(int, raw.split(",")))
    return result if result[0] < world.size**2 else None


def rank_actions(model, world, state):
    prompt = prefix(describe(world, state), "Forschung")
    tokens = [BOS] + encode(prompt)
    if len(tokens) > model.arch.context:
        raise Denied("Welt passt nicht in den Modellkontext; keine stille Kürzung.")
    logits = model.forward(np.asarray([tokens]), ["Forschung"])[0, -1]
    return sorted(ACTIONS, key=lambda action: float(logits[ord(action)]), reverse=True)


def state_value(world, predicted):
    position, held, opened = predicted
    score = float(
        (bool(world.task & 1) and position == world.goal)
        + (bool(world.task & 2) and bool(held))
        + (bool(world.task & 4) and bool(opened))
    )
    target = (
        world.goal if world.task & 1 else (world.key if not held else world.door[0])
    )
    y, x = divmod(position, world.size)
    ty, tx = divmod(target, world.size)
    return score - 0.01 * (abs(y - ty) + abs(x - tx))


def choose_action(
    model,
    world,
    state,
    mode="policy",
    stop=lambda: False,
    planning=None,
    visits=None,
    dynamics=None,
    skills=None,
):
    """Gelernte Übergänge, explizite Zielheuristik; kein Zugriff auf Referenzphysik."""
    if mode in ("planner", "adaptive"):

        def predict(current, action):
            if mode == "adaptive":
                remembered = (
                    dynamics.predict(world, current, action)
                    if dynamics is not None
                    else None
                )
                return (
                    remembered
                    if remembered is not None
                    else constrained_prediction(model, world, current, action, stop)
                )
            return state_prediction(model, world, current, action, stop)

        action, prediction, _ = search(
            state,
            lambda current: rank_actions(model, world, current),
            predict,
            lambda current: state_value(world, current),
            planning or SearchLimits(),
            visits=visits,
            stop=stop,
            macros=skills.proposals
            if mode == "adaptive" and skills is not None
            else None,
            goal=lambda current: success(world, current),
        )
        return action, prediction
    ordered = rank_actions(model, world, state)
    proposals = []
    for action in ordered[: 2 if mode == "lookahead" else 1]:
        if stop():
            break
        predicted = state_prediction(model, world, state, action, stop)
        score = state_value(world, predicted) if predicted is not None else -1000.0
        proposals.append((score, action, predicted))
    if not proposals:
        return ordered[0], None
    best = (
        max(enumerate(proposals), key=lambda item: (item[1][0], -item[0]))[1]
        if mode == "lookahead"
        else proposals[0]
    )
    return best[1], best[2]


def evaluate_worlds(
    model,
    worlds,
    mode,
    max_steps,
    stop=lambda: False,
    *,
    planning=None,
    memory=None,
    dynamics=None,
    skills=None,
):
    outcomes = []
    predictions = correct = 0
    retrieval_before = (
        (dynamics.queries, dynamics.hits) if dynamics is not None else (0, 0)
    )
    model_sha = hashlib.sha256(model.encode()).hexdigest() if memory is not None else ""
    for world in worlds:
        if stop():
            break
        state = (0, 0, 0)
        visits: dict[tuple[tuple[int, int, int], str], int] = {}
        transitions = []
        reason = "step_limit"
        steps = 0
        for index in range(max_steps):
            if stop():
                reason = "interrupted"
                break
            action, predicted = choose_action(
                model, world, state, mode, stop, planning, visits, dynamics, skills
            )
            if stop():
                reason = "interrupted"
                break
            new = step(world, state, action)
            transitions.append({"before": state, "action": action, "after": new})
            visits[(state, action)] = visits.get((state, action), 0) + 1
            predictions += 1
            correct += int(predicted == new)
            state = new
            steps = index + 1
            if success(world, state):
                reason = "success"
                break
        episode_id = (
            memory.record(world, transitions, model_sha, reason)
            if memory is not None
            else None
        )
        outcomes.append(
            {
                "experience": episode_id,
                "family": world.family,
                "split": world.split,
                "task": world.task,
                "status": reason,
                "steps": steps,
            }
        )
        if reason == "interrupted":
            break
    completed = sum(row["status"] != "interrupted" for row in outcomes)
    solved = sum(row["status"] == "success" for row in outcomes)
    return {
        "planned": len(worlds),
        "completed": completed,
        "solved": solved,
        "success_rate": solved / completed if completed else 0.0,
        "complete": completed == len(worlds),
        "prediction_accuracy": correct / predictions if predictions else 0.0,
        "predictions": predictions,
        "episodes": outcomes,
        "retrieval_queries": dynamics.queries - retrieval_before[0]
        if dynamics is not None
        else 0,
        "retrieval_hits": dynamics.hits - retrieval_before[1]
        if dynamics is not None
        else 0,
    }


def adapt_settings(settings, history):
    """Nur vollständige Validierung, mindestens acht Episoden über zwei Läufe."""
    if not settings.auto:
        return settings
    recent = [
        row
        for row in history
        if row.get("size") == settings.size
        and row.get("max_steps") == settings.max_steps
        and row.get("complete") is True
        and row.get("plan_strategy", settings.plan_strategy) == settings.plan_strategy
    ][-4:]
    total = sum(row["cases"] for row in recent)
    if len(recent) < 2 or total < 8:
        return settings
    rate = sum(row["solved"] for row in recent) / total
    delta = 1 if rate >= 0.8 else (-1 if rate <= 0.2 else 0)
    return replace(
        settings,
        size=min(settings.max_size, max(settings.min_size, settings.size + delta)),
    ).validate()


class WorldLab:
    def __init__(self, learner):
        self.learner = learner
        self.store = learner.store
        self.memory = EpisodeMemory(self.store)
        self.root = Path(learner.root) / "worldlab"
        self.root.mkdir(exist_ok=True)
        self.settings = Settings.load(self.store.get_state("worldlab_settings", {}))
        self.thread = None
        self.stop_event = threading.Event()
        self.guard = threading.RLock()
        self.state = "idle"
        self.report = self.store.get_state("worldlab_report", None)
        self.error = ""
        self.preview = None
        self.preview_state = (0, 0, 0)
        self.preview_steps = 0
        self.preview_visits = {}
        self.preview_trace = []
        self.candidate = None
        self.candidate_source = None
        self.dynamics = ObservationModel(self.settings.memory_support)
        self.skills = SkillBank(
            self.settings.skill_capacity, self.settings.skill_families
        )
        from .switchlab import SwitchLab

        self.switchlab = SwitchLab(self)

    def source_signature(self):
        with self.learner.lock:
            brain = self.learner.brain
            return {
                "weights": hashlib.sha256(brain.encode()).hexdigest(),
                "data": digest(
                    {
                        s: brain.corpus.split_digest(s)
                        for s in ("train", "validation", "sealed")
                    }
                ),
            }

    def save_candidate(self, model, variant):
        payload = model.encode()
        sha = hashlib.sha256(payload).hexdigest()
        corpus_payload = canonical(
            {"schema": 2, "examples": [asdict(e) for e in model.corpus.examples]}
        )
        if len(corpus_payload) > 24 * 1024**2:
            raise Denied(
                "Weltlabor-Korpus überschreitet 24 MiB; Kampagne verkleinern oder zurücksetzen."
            )
        experience_payload = canonical(
            {
                "schema": 1,
                "dynamics": self.dynamics.serialize(),
                "skills": self.skills.serialize(),
                "switch": self.switchlab.model.serialize(),
            }
        )
        if len(experience_payload) > 2 * 1024**2:
            raise Denied("Erfahrungsmodell überschreitet 2 MiB.")
        esha = hashlib.sha256(experience_payload).hexdigest()
        atomic_write(self.root / (esha + ".experience.json"), experience_payload)
        csha = hashlib.sha256(corpus_payload).hexdigest()
        atomic_write(self.root / (sha + ".npz"), payload)
        atomic_write(self.root / (csha + ".corpus.json"), corpus_payload)
        pointer = {
            "experience": esha,
            "weights": sha,
            "corpus": csha,
            "source": self.candidate_source,
            "variant": variant,
        }
        path = self.root / "candidate.json"
        if path.exists():
            atomic_write(self.root / "previous.json", path.read_bytes())
        atomic_write(path, canonical(pointer))
        keep = {sha + ".npz", csha + ".corpus.json", esha + ".experience.json"}
        if (self.root / "previous.json").exists():
            previous = read_json(self.root / "previous.json")
            if previous.get("experience"):
                keep.add(previous["experience"] + ".experience.json")
            keep.update(
                (previous["weights"] + ".npz", previous["corpus"] + ".corpus.json")
            )
        for old in self.root.iterdir():
            if (
                old.suffix in (".npz", ".json")
                and re.fullmatch(
                    r"[a-f0-9]{64}(?:\.corpus|\.experience)?\.(?:npz|json)", old.name
                )
                and old.name not in keep
            ):
                old.unlink()

    def resume(self):
        pointer = read_json(self.root / "candidate.json")
        if pointer.get("source") != self.source_signature():
            raise Denied(
                "Aktives Modell oder freigegebene Daten verändert. Weltlabor-Kandidaten zurücksetzen."
            )
        for key in ("weights", "corpus"):
            if not isinstance(pointer.get(key), str) or not re.fullmatch(
                "[a-f0-9]{64}", pointer[key]
            ):
                raise Denied("Beschädigter Weltlabor-Zeiger.")
        weight = self.root / (pointer["weights"] + ".npz")
        corpus = self.root / (pointer["corpus"] + ".corpus.json")
        if (
            weight.is_symlink()
            or corpus.is_symlink()
            or weight.stat().st_size > 32 * 1024**2
            or corpus.stat().st_size > 24 * 1024**2
        ):
            raise Denied("Unzulässiger Weltlabor-Checkpoint.")
        payload = weight.read_bytes()
        if (
            hashlib.sha256(payload).hexdigest() != pointer["weights"]
            or hashlib.sha256(corpus.read_bytes()).hexdigest() != pointer["corpus"]
        ):
            raise Denied("Weltlabor-Checkpoint beschädigt.")
        candidate = TextBrain.decode(payload)
        candidate.corpus = Corpus.load(corpus)
        dynamics = ObservationModel(self.settings.memory_support)
        skills = SkillBank(self.settings.skill_capacity, self.settings.skill_families)
        if "experience" in pointer:
            esha = pointer["experience"]
            if not isinstance(esha, str) or not re.fullmatch("[a-f0-9]{64}", esha):
                raise Denied("Ungültiger Erfahrungszeiger.")
            path = self.root / (esha + ".experience.json")
            if path.is_symlink() or path.stat().st_size > 2 * 1024**2:
                raise Denied("Unzulässiger Erfahrungscheckpoint.")
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != esha:
                raise Denied("Beschädigter Erfahrungscheckpoint.")
            import json

            saved = json.loads(data)
            if not isinstance(saved, dict) or saved.get("schema") != 1:
                raise Denied("Ungültiges Erfahrungsformat.")
            dynamics = ObservationModel.load(saved["dynamics"])
            skills = SkillBank.load(saved["skills"])
            dynamics.min_support = self.settings.memory_support
            skills.capacity = self.settings.skill_capacity
            skills.min_families = self.settings.skill_families
            skills.patterns = dict(
                sorted(
                    skills.patterns.items(),
                    key=lambda item: (-len(item[1]), len(item[0]), item[0]),
                )[: skills.capacity]
            )
        if "experience" in pointer and "switch" in saved:
            from .switchlab import SwitchDynamics

            self.switchlab.model = SwitchDynamics.load(saved["switch"])
        self.candidate = candidate
        self.dynamics, self.skills = dynamics, skills
        self.candidate_source = pointer["source"]

    def reset(self):
        if self.busy:
            raise Denied("Weltlabor zuerst stoppen.")
        if (self.root / "candidate.json").exists():
            atomic_write(
                self.root / "previous.json", (self.root / "candidate.json").read_bytes()
            )
            (self.root / "candidate.json").unlink()
        self.candidate = None
        self.candidate_source = None
        self.dynamics = ObservationModel(self.settings.memory_support)
        self.skills = SkillBank(
            self.settings.skill_capacity, self.settings.skill_families
        )
        from .switchlab import SwitchDynamics

        self.switchlab.model = SwitchDynamics()
        self.store.set_state("strategy_controller", {})
        self.store.set_state("strategy_history", [])
        return {"status": "Kandidaten zurückgesetzt; aktives Modell unverändert"}

    @property
    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def configure(self, values):
        if not isinstance(values, dict):
            raise Denied("Weltlabor-Einstellungen müssen ein JSON-Objekt sein.")
        with self.guard:
            if self.busy:
                raise Denied("Weltlabor vor Einstellungsänderungen stoppen.")
            current = asdict(self.settings)
            current.update(values)
            self.settings = Settings.load(current)
            self.dynamics.min_support = self.settings.memory_support
            self.skills.capacity = self.settings.skill_capacity
            self.skills.min_families = self.settings.skill_families
            self.skills.patterns = dict(
                sorted(
                    self.skills.patterns.items(),
                    key=lambda item: (-len(item[1]), len(item[0]), item[0]),
                )[: self.skills.capacity]
            )
            self.store.set_state("worldlab_settings", asdict(self.settings))
            self.store.event("worldlab_settings", asdict(self.settings))
        return self.status()

    def status(self):
        from .strategy import status as strategy_status

        return {
            "state": self.state,
            "busy": self.busy,
            "settings": asdict(self.settings),
            "error": self.error,
            "report": self.report,
            "memory": self.memory.summary(),
            "world_model": self.dynamics.summary(),
            "switch": self.store.get_state("switch_report", None),
            "strategy_controller": strategy_status(self.store, self.settings, self.source_signature() if self.settings.auto_strategy else None),
            "skills": self.skills.summary(),
            "transfer": self.store.get_state("worldlab_transfer", None),
        }

    def tune_strategy(self, physics, model, groups, owner_settings):
        from .strategy import compare
        from .switchlab import evaluate as evaluate_switches

        source = self.source_signature()
        model_sha = hashlib.sha256(model.encode()).hexdigest()
        def stopped():
            return self.stop_event.is_set() or self.learner.interrupted()
        def unchanged():
            return (source == self.source_signature()
                    and model_sha == hashlib.sha256(model.encode()).hexdigest())
        def evaluate(group, trial, stop):
            if physics == "switch":
                return evaluate_switches(model, self.switchlab.model, group, trial, stop)
            return evaluate_worlds(model, group, "adaptive", trial.max_steps, stop,
                planning=SearchLimits(trial.plan_depth, trial.plan_width, trial.plan_nodes, trial.plan_strategy),
                dynamics=self.dynamics if trial.use_memory else None,
                skills=self.skills if trial.use_skills else None)
        return compare(self.store, physics, owner_settings, source, model_sha,
                       groups, evaluate, stopped, unchanged)

    def new_world(self, seed=None):
        self.preview = generate(
            self.settings.size, secrets.randbelow(2**63) if seed is None else seed, 7
        )
        self.preview_state = (0, 0, 0)
        self.preview_steps = 0
        self.preview_visits = {}
        self.preview_trace = []
        return {
            "observation": describe(self.preview, self.preview_state),
            "actions": "N S E W T O",
            "done": False,
        }

    def act(self, action):
        if self.preview is None:
            raise Denied("Zuerst eine Welt erzeugen.")
        if (
            success(self.preview, self.preview_state)
            or self.preview_steps >= self.settings.max_steps
        ):
            raise Denied("Episode beendet; neue Welt erzeugen.")
        if action == "UGIN":
            if self.candidate is None and (self.root / "candidate.json").exists():
                self.resume()
            if (
                self.candidate is not None
                and self.candidate_source != self.source_signature()
            ):
                raise Denied("Ausgangsmodell/-daten verändert; Weltlabor zurücksetzen.")
            with self.learner.lock:
                model = (
                    self.candidate if self.candidate is not None else self.learner.brain
                )
            from .strategy import effective_settings
            active_settings = effective_settings(self.store, "maze", self.settings, self.source_signature())
            action, _ = choose_action(
                model,
                self.preview,
                self.preview_state,
                self.settings.preview_mode,
                planning=SearchLimits(
                    self.settings.plan_depth,
                    self.settings.plan_width,
                    self.settings.plan_nodes,
                    active_settings.plan_strategy,
                ),
                visits=self.preview_visits,
                dynamics=self.dynamics if self.settings.use_memory else None,
                skills=self.skills if self.settings.use_skills else None,
            )
        before = self.preview_state
        self.preview_state = step(self.preview, before, action)
        self.preview_visits[(before, action)] = (
            self.preview_visits.get((before, action), 0) + 1
        )
        self.preview_trace.append(
            {"before": before, "action": action, "after": self.preview_state}
        )
        self.preview_steps += 1
        if (
            success(self.preview, self.preview_state)
            or self.preview_steps >= self.settings.max_steps
        ):
            self.memory.record(
                self.preview,
                self.preview_trace,
                "interactive-owner-session",
                "success"
                if success(self.preview, self.preview_state)
                else "step_limit",
            )
        return {
            "action": action,
            "observation": describe(self.preview, self.preview_state),
            "steps": self.preview_steps,
            "done": success(self.preview, self.preview_state),
            "truncated": self.preview_steps >= self.settings.max_steps,
        }

    def stop(self):
        self.stop_event.set()
        self.learner.stop()

    def start(self):
        return self._launch(self.campaign, "running")

    def start_switch(self):
        return self._launch(self.switchlab.run_cycles, "switch_learning")

    def start_transfer(self):
        from .transfer import transfer

        return self._launch(lambda: transfer(self), "checking_transfer")

    def _launch(self, operation, state):
        with self.guard:
            if self.busy:
                raise Denied("Ein Weltlabor läuft bereits.")
            if self.learner.thread and self.learner.thread.is_alive():
                raise Denied("Normales Training zuerst stoppen.")
            if self.learner.recovery_required:
                raise Denied("Integritäts-/Wiederherstellungssperre aktiv.")
            self.stop_event.clear()
            self.learner.stop_event.clear()
            self.learner.pause_event.clear()
            self.state = state
            self.error = ""

            def worker():
                try:
                    operation()
                except Exception as exc:
                    self.error = str(exc)[:500]
                    self.state = (
                        "stopped"
                        if self.stop_event.is_set() or self.learner.stop_event.is_set()
                        else "error"
                    )
                    if self.state == "error":
                        self.learner.diagnose(exc)

            self.thread = threading.Thread(target=worker, daemon=True)
            self.thread.start()
        return {
            "status": "Übernahmeprüfung gestartet; Gewichte nur nach bestandenen Prüfungen"
            if state == "checking_transfer"
            else "gestartet; ausschließlich Kandidatenkopien"
        }

    def campaign(self):
        if self.learner.recovery_required:
            raise Denied("Integritäts-/Wiederherstellungssperre aktiv.")
        for _ in range(self.settings.cycles):
            if self.stop_event.is_set() or self.learner.stop_event.is_set():
                break
            self.run()
        return self.report

    def run(self):
        self.state = "running"
        if self.learner.recovery_required:
            raise Denied("Integritäts-/Wiederherstellungssperre aktiv.")
        owner_settings = self.settings.validate()
        from .strategy import effective_settings
        settings = effective_settings(self.store, "maze", owner_settings, self.source_signature())
        run_seed = secrets.randbelow(2**31)
        if (
            self.candidate is None
            and (self.root / "candidate.json").exists()
            and not settings.from_zero
        ):
            self.resume()
        current_source = self.source_signature()
        if (
            self.candidate_source is not None
            and self.candidate_source != current_source
        ):
            raise Denied("Ausgangsmodell/-daten verändert; Weltlabor zurücksetzen.")
        self.candidate_source = current_source
        with self.learner.lock:
            base = (
                self.candidate.clone()
                if self.candidate is not None and not settings.from_zero
                else self.learner.brain.clone()
            )
        source_sha = hashlib.sha256(base.encode()).hexdigest()

        def generation_stop():
            return self.stop_event.is_set() or self.learner.stop_event.is_set()

        train = suite(
            settings.size,
            "train",
            settings.train_worlds,
            run_seed,
            settings.max_steps,
            should_stop=generation_stop,
        )
        valid = suite(
            settings.size,
            "validation",
            settings.test_worlds,
            run_seed + 1,
            settings.max_steps,
            should_stop=generation_stop,
        )
        transfer = suite(
            settings.size,
            "validation",
            settings.test_worlds,
            run_seed + 2,
            settings.max_steps,
            transfer=True,
            should_stop=generation_stop,
        )
        rows = training_examples(train) + self.memory.replay_examples()
        baseline_dynamics = ObservationModel.load(self.dynamics.serialize())
        baseline_skills = SkillBank.load(self.skills.serialize())
        for world, transitions, status in self.memory.checked_training_episodes():
            for row in transitions:
                if generation_stop():
                    raise Denied("Erfahrungslernen gestoppt.")
                self.dynamics.learn(
                    world, tuple(row["before"]), row["action"], tuple(row["after"])
                )
            if status == "success":
                self.skills.observe(
                    world, "".join(row["action"] for row in transitions)
                )
        from .worlds import solve

        for world in train:
            if generation_stop():
                raise Denied("Erfahrungslernen gestoppt.")
            actions = "".join(solve(world))
            self.skills.observe(world, actions)
            current = (0, 0, 0)
            for index, action in enumerate(actions):
                if index % 3 == 0:
                    for probe in ACTIONS:
                        self.dynamics.learn(
                            world, current, probe, step(world, current, probe)
                        )
                new = step(world, current, action)
                self.dynamics.learn(world, current, action, new)
                current = new

        cases = valid + transfer
        required = max(
            [
                len(encode(prefix(e.question, e.domain))) + len(encode(e.answer)) + 2
                for e in rows
            ]
            + [
                len(
                    encode(
                        prefix(
                            describe(w, (w.size**2 - 1, 1, 1), 1) + " nach N?",
                            "Forschung",
                        )
                    )
                )
                + 14
                for w in cases
            ]
        )
        if required > 1024:
            raise Denied(
                "Diese Welt benötigt mehr als 1024 Kontextbytes. Größe oder Aufgabenkomplexität reduzieren."
            )
        context = max(base.arch.context, required)
        if context > base.arch.context:
            base = base.grow(layers=0, context=context)
        corpus = Corpus(base.corpus.examples + rows)
        if len(corpus.examples) > 20000:
            raise Denied(
                "Kampagnenbudget: höchstens 20000 Beispiele; Umfang verkleinern oder Kampagne zurücksetzen."
            )
        results = []
        best = None
        best_score = -1.0
        best_model = None

        def interrupted():
            return self.stop_event.is_set() or self.learner.interrupted()

        for repeat in range(settings.repeats):
            for variant in settings.variants:
                if interrupted():
                    break
                if variant == "layer" and base.arch.layers >= 6:
                    self.store.event(
                        "worldlab_budget",
                        "Zusatzschicht bei sechs Schichten übersprungen.",
                    )
                    continue
                candidate = (
                    TextBrain(base.arch, seed=run_seed + repeat)
                    if settings.from_zero
                    else base.clone()
                )
                if variant == "layer":
                    candidate = candidate.grow(layers=1)
                candidate.corpus = corpus
                mode = (
                    variant
                    if variant in ("lookahead", "planner", "adaptive")
                    else "policy"
                )
                deadline = time.monotonic() + settings.seconds

                def stop(deadline=deadline):
                    return interrupted() or time.monotonic() > deadline

                start = time.monotonic()
                cpu = time.process_time()
                before = evaluate_worlds(
                    candidate,
                    valid,
                    mode,
                    settings.max_steps,
                    stop,
                    planning=SearchLimits(
                        settings.plan_depth, settings.plan_width, settings.plan_nodes, settings.plan_strategy
                    ),
                    memory=self.memory,
                    dynamics=baseline_dynamics if settings.use_memory else None,
                    skills=baseline_skills if settings.use_skills else None,
                )
                before_transfer = evaluate_worlds(
                    candidate,
                    transfer,
                    mode,
                    settings.max_steps,
                    stop,
                    planning=SearchLimits(
                        settings.plan_depth, settings.plan_width, settings.plan_nodes, settings.plan_strategy
                    ),
                    memory=self.memory,
                    dynamics=baseline_dynamics if settings.use_memory else None,
                    skills=baseline_skills if settings.use_skills else None,
                )
                training = (
                    candidate.train(
                        epochs=settings.updates,
                        seed=run_seed + repeat,
                        should_stop=stop,
                        focus_domain="Forschung",
                        focus_family="world-v1:",
                    )
                    if not stop()
                    else {"interrupted": True, "updates": 0}
                )
                after = evaluate_worlds(
                    candidate,
                    valid,
                    mode,
                    settings.max_steps,
                    stop,
                    planning=SearchLimits(
                        settings.plan_depth, settings.plan_width, settings.plan_nodes, settings.plan_strategy
                    ),
                    memory=self.memory,
                    dynamics=self.dynamics if settings.use_memory else None,
                    skills=self.skills if settings.use_skills else None,
                )
                composed = evaluate_worlds(
                    candidate,
                    transfer,
                    mode,
                    settings.max_steps,
                    stop,
                    planning=SearchLimits(
                        settings.plan_depth, settings.plan_width, settings.plan_nodes, settings.plan_strategy
                    ),
                    memory=self.memory,
                    dynamics=self.dynamics if settings.use_memory else None,
                    skills=self.skills if settings.use_skills else None,
                )
                complete = (
                    before["complete"]
                    and before_transfer["complete"]
                    and after["complete"]
                    and composed["complete"]
                    and not training["interrupted"]
                )
                rollout = (
                    evaluate_worlds(
                        candidate,
                        train[:1],
                        mode,
                        min(16, settings.max_steps),
                        stop,
                        planning=SearchLimits(
                            settings.plan_depth,
                            settings.plan_width,
                            settings.plan_nodes,
                            settings.plan_strategy,
                        ),
                        memory=self.memory,
                        dynamics=self.dynamics if settings.use_memory else None,
                        skills=self.skills if settings.use_skills else None,
                    )
                    if complete and not stop()
                    else None
                )
                entry = {
                    "training_rollout": rollout,
                    "variant": variant,
                    "repeat": repeat,
                    "training": training,
                    "before": before,
                    "before_transfer": before_transfer,
                    "validation": after,
                    "transfer": composed,
                    "complete": complete,
                    "architecture": asdict(candidate.arch),
                    "seconds": time.monotonic() - start,
                    "cpu_seconds": time.process_time() - cpu,
                    "seed": run_seed + repeat,
                }
                results.append(entry)
                score = (after["success_rate"] + composed["success_rate"]) / 2
                if complete and score > best_score:
                    best_score = score
                    best = entry
                    best_model = candidate
                self.store.event(
                    "worldlab_candidate",
                    {
                        "variant": variant,
                        "complete": complete,
                        "success_rate": after["success_rate"],
                        "transfer_rate": composed["success_rate"],
                    },
                )
        sealed = None
        if best_model is not None and best is not None and not interrupted():
            hidden = suite(
                settings.size,
                "sealed",
                settings.test_worlds,
                run_seed + 3,
                settings.max_steps,
                transfer=True,
                should_stop=generation_stop,
            )
            deadline = time.monotonic() + settings.seconds
            sealed = evaluate_worlds(
                best_model,
                hidden,
                best["variant"]
                if best["variant"] in ("lookahead", "planner", "adaptive")
                else "policy",
                settings.max_steps,
                lambda: interrupted() or time.monotonic() > deadline,
                planning=SearchLimits(
                    settings.plan_depth, settings.plan_width, settings.plan_nodes, settings.plan_strategy
                ),
                memory=self.memory,
                dynamics=self.dynamics if settings.use_memory else None,
                skills=self.skills if settings.use_skills else None,
            )
            self.candidate = best_model
            self.save_candidate(best_model, best["variant"])
        tuning = None
        if best_model is not None and self.candidate is best_model and not interrupted():
            tuning = self.tune_strategy("maze", best_model, [valid, transfer], owner_settings)
        report = {
            "strategy_comparison": tuning,
            "schema": 1,
            "run_seed": run_seed,
            "settings": asdict(settings),
            "source_sha256": source_sha,
            "training_topologies": len(train),
            "teaching_examples": len(rows),
            "experience_model": self.dynamics.summary(),
            "skills": self.skills.summary(),
            "results": results,
            "selected_variant": best["variant"] if best else None,
            "sealed_audit": sealed,
            "active_model_changed": False,
            "scope": "Neue Kartentopologien; Transfer kombiniert zurückgehaltene Zielkonjunktionen. Kontrollierte Mini-Sprache, keine allgemeine Sprach-/SI-Prüfung.",
            "grader": "Separate Referenzfunktionen im selben Prozess; nicht gegen manipulierten Modell-Quellcode abgesichert.",
        }
        history = self.store.get_state("worldlab_history", [])
        if best:
            history.append(
                {
                    "size": settings.size,
                    "max_steps": settings.max_steps,
                    "plan_strategy": settings.plan_strategy,
                    "cases": best["validation"]["completed"],
                    "solved": best["validation"]["solved"],
                    "complete": best["complete"],
                }
            )
            self.store.set_state("worldlab_history", history[-20:])
        self.settings = replace(adapt_settings(settings, history), plan_strategy=owner_settings.plan_strategy)
        self.store.set_state("worldlab_settings", asdict(self.settings))
        report["next_size"] = self.settings.size
        atomic_write(self.root / "report.json", canonical(report))
        reports = self.root / "reports"
        reports.mkdir(exist_ok=True)
        atomic_write(reports / (str(run_seed) + ".json"), canonical(report))
        for old in sorted(reports.glob("*.json"), key=lambda p: p.stat().st_mtime)[
            :-20
        ]:
            old.unlink()
        # IPC/Status enthält nur Zusammenfassung; vollständiger Bericht bleibt lokal.
        compact = {
            k: report[k]
            for k in (
                "run_seed",
                "selected_variant",
                "active_model_changed",
                "next_size",
                "teaching_examples",
            )
        }
        compact["variants"] = [
            {
                "variant": r["variant"],
                "repeat": r["repeat"],
                "complete": r["complete"],
                "validation": r["validation"]["success_rate"],
                "transfer": r["transfer"]["success_rate"],
            }
            for r in results
        ]
        compact["sealed_success"] = sealed["success_rate"] if sealed else None
        self.store.set_state("worldlab_report", compact)
        self.report = compact
        self.state = (
            "stopped"
            if self.stop_event.is_set() or self.learner.stop_event.is_set()
            else "done"
        )
        return compact

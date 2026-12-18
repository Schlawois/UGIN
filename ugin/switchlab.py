"""Zweite Lernphysik, gleiche Textgewichte und gemeinsame Kandidaten-/Korpuswege."""

import secrets
import time
from dataclasses import asdict, replace

import numpy as np

from .common import Denied, atomic_write, canonical
from .corpus import Corpus, Example
from .planning import SearchLimits, search
from .switches import describe, solve, step, suite
from .textbrain import BOS, TextBrain, encode, prefix


class SwitchDynamics:
    def __init__(self):
        self.rules = {}

    def learn(self, world, before, action, after):
        if world.split != "train" or step(world, before, action) != after:
            raise Denied("Keine gültige Schaltlehrerfahrung.")
        for bit in range(world.size):
            key = ((before >> bit) & 1, (world.columns[int(action)] >> bit) & 1)
            outcome = (after >> bit) & 1
            self.rules.setdefault(key, set()).add(outcome)

    def predict(self, world, state, action):
        result = 0
        for bit in range(world.size):
            key = ((state >> bit) & 1, (world.columns[int(action)] >> bit) & 1)
            values = self.rules.get(key, set())
            if len(values) != 1:
                return None
            result |= next(iter(values)) << bit
        return result

    def serialize(self):
        return {
            "schema": 1,
            "rules": [
                list(key) + [sorted(values)]
                for key, values in sorted(self.rules.items())
            ],
        }

    @classmethod
    def load(cls, data):
        if (
            not isinstance(data, dict)
            or data.get("schema") != 1
            or not isinstance(data.get("rules"), list)
            or len(data["rules"]) > 4
        ):
            raise Denied("Ungültiges Schaltgedächtnis.")
        result = cls()
        for row in data["rules"]:
            if (
                not isinstance(row, list)
                or len(row) != 3
                or any(type(x) is not int or x not in (0, 1) for x in row[:2])
                or not isinstance(row[2], list)
                or not 1 <= len(row[2]) <= 2
                or any(type(v) is not int or v not in (0, 1) for v in row[2])
            ):
                raise Denied("Ungültige Schaltregel.")
            key = tuple(row[:2])
            if key in result.rules:
                raise Denied("Doppelte Schaltregel.")
            result.rules[key] = set(row[2])
        return result


def predict(model, memory, world, state, action, stop):
    remembered = memory.predict(world, state, action)
    if remembered is not None:
        return remembered
    tokens = [BOS] + encode(
        prefix(describe(world, state) + " nach " + action + "?", "Logik")
    )
    if len(tokens) + world.size > model.arch.context:
        raise Denied("Schaltwelt passt nicht in den Kontext.")
    answer = ""
    for _ in range(world.size):
        if stop():
            return None
        logits = model.forward(np.asarray([tokens]), ["Logik"])[0, -1]
        character = "1" if logits[ord("1")] > logits[ord("0")] else "0"
        answer += character
        tokens.append(ord(character))
    return int(answer, 2)


def action(model, memory, world, state, limits, visits, stop):
    def rank(current):
        tokens = [BOS] + encode(prefix(describe(world, current), "Logik"))
        if len(tokens) > model.arch.context:
            raise Denied("Schaltwelt passt nicht in den Kontext.")
        logits = model.forward(np.asarray([tokens]), ["Logik"])[0, -1]
        return sorted(
            "01234567"[: world.size], key=lambda a: float(logits[ord(a)]), reverse=True
        )

    return search(
        state,
        rank,
        lambda s, a: predict(model, memory, world, s, a, stop),
        lambda s: -float((world.goal ^ s).bit_count()),
        limits,
        visits,
        stop,
        goal=lambda s: s == world.goal,
    )[:2]


def evaluate(model, memory, worlds, settings, stop):
    memory = memory if settings.use_memory else SwitchDynamics()
    rows = []
    correct = count = 0
    limits = SearchLimits(settings.plan_depth, settings.plan_width, settings.plan_nodes, settings.plan_strategy)
    for world in worlds:
        if stop():
            break
        state = 0
        visits: dict[tuple[int, str], int] = {}
        status = "step_limit"
        steps = 0
        for _ in range(settings.max_steps):
            if stop():
                status = "interrupted"
                break
            chosen, predicted = action(
                model, memory, world, state, limits, visits, stop
            )
            if stop():
                status = "interrupted"
                break
            new = step(world, state, chosen)
            count += 1
            correct += int(predicted == new)
            visits[(state, chosen)] = visits.get((state, chosen), 0) + 1
            state = new
            steps += 1
            if state == world.goal:
                status = "success"
                break
        rows.append(
            {
                "family": world.family,
                "split": world.split,
                "bits": world.size,
                "steps": steps,
                "status": status,
            }
        )
    completed = sum(r["status"] != "interrupted" for r in rows)
    return {
        "planned": len(worlds),
        "completed": completed,
        "complete": completed == len(worlds),
        "solved": sum(r["status"] == "success" for r in rows),
        "prediction_accuracy": correct / count if count else 0.0,
        "episodes": rows,
    }


def evaluate_policy(model, worlds, settings, stop=lambda: False):
    """Gewichtsprüfung ohne Regeln, Lehrer, Zustandsvorhersage oder Planer."""
    rows = []
    for world in worlds:
        if stop():
            break
        state = 0
        status = "step_limit"
        steps = 0
        for _ in range(settings.max_steps):
            if stop():
                status = "interrupted"
                break
            tokens = [BOS] + encode(prefix(describe(world, state), "Logik"))
            if len(tokens) > model.arch.context:
                raise Denied("Schaltprüfung passt nicht in den Modellkontext.")
            logits = model.forward(np.asarray([tokens]), ["Logik"])[0, -1]
            indices = [ord(a) for a in "01234567"[:world.size]]
            if not np.isfinite(logits[indices]).all():
                raise Denied("Nichtendliche Aktionswerte in der Schaltprüfung.")
            if stop():
                status = "interrupted"
                break
            chosen = str(int(np.argmax(logits[indices])))
            state = step(world, state, chosen)
            steps += 1
            if state == world.goal:
                status = "success"
                break
        rows.append({"family": world.family, "split": world.split,
                     "bits": world.size, "steps": steps, "status": status})
    completed = sum(r["status"] != "interrupted" for r in rows)
    return {"planned": len(worlds), "completed": completed,
            "complete": completed == len(worlds),
            "solved": sum(r["status"] == "success" for r in rows),
            "mode": "weights_only", "episodes": rows}


def curriculum_key(settings):
    return {name: getattr(settings, name) for name in (
        "switch_bits", "max_steps", "plan_strategy", "plan_depth", "plan_width", "plan_nodes"
    )}


def adapt_switch_settings(settings, history):
    """Nur vollständige Validierungsgruppen, niemals versiegelte Ergebnisse."""
    if not settings.auto:
        return settings
    recent = [r for r in history if r.get("key") == curriculum_key(settings)
              and r.get("complete") is True
              and type(r.get("planned")) is int and 2 <= r["planned"] <= 12
              and type(r.get("solved")) is int and 0 <= r["solved"] <= r["planned"]][-4:]
    total = sum(r["planned"] for r in recent)
    if len(recent) < 2 or total < 8:
        return settings
    rate = sum(r["solved"] for r in recent) / total
    delta = 1 if rate >= .8 else (-1 if rate <= .2 else 0)
    return replace(settings, switch_bits=min(settings.switch_max_bits,
        max(settings.switch_min_bits, settings.switch_bits + delta))).validate()


class SwitchLab:
    def __init__(self, parent):
        self.parent = parent
        self.model = SwitchDynamics()

    def run_cycles(self):
        result = None
        cycles = self.parent.settings.cycles
        for _ in range(cycles):
            if self.parent.stop_event.is_set() or self.parent.learner.interrupted():
                break
            result = self.run()
            if not result["complete"]:
                break
        return result

    def run(self):
        lab = self.parent
        learner = lab.learner
        owner_settings = lab.settings
        from .strategy import effective_settings
        s = effective_settings(lab.store, "switch", owner_settings, lab.source_signature())
        if learner.recovery_required:
            raise Denied("Wiederherstellungssperre aktiv.")
        if lab.candidate is None and (lab.root / "candidate.json").exists():
            lab.resume()
        source = lab.source_signature()
        if lab.candidate_source is not None and source != lab.candidate_source:
            raise Denied("Ausgangsdaten verändert; Kandidaten zurücksetzen.")
        lab.candidate_source = source
        with learner.lock:
            base = (
                lab.candidate.clone()
                if lab.candidate is not None and not s.from_zero
                else learner.brain.clone()
            )
        seed = secrets.randbelow(2**31)
        deadline = time.monotonic() + s.seconds

        def stop():
            return (
                lab.stop_event.is_set()
                or learner.interrupted()
                or time.monotonic() > deadline
            )

        train = suite(s.switch_bits, "train", s.train_worlds, seed, stop)
        valid = suite(s.switch_bits, "validation", s.test_worlds, seed + 1, stop)
        transfer = suite(
            min(8, s.switch_bits + 1), "validation", s.test_worlds, seed + 2, stop
        )
        old_memory = SwitchDynamics.load(self.model.serialize())
        memory = SwitchDynamics.load(self.model.serialize())
        examples = []
        for world in train:
            if stop():
                raise Denied("Schaltlernen gestoppt.")
            # Eigene sichere Ursache-Wirkungs-Experimente; kein autonomer Hostzugriff.
            for state in (0, 2**world.size - 1):
                for a in "01234567"[: world.size]:
                    after = step(world, state, a)
                    memory.learn(world, state, a, after)
                    examples.append(
                        Example(
                            "Logik",
                            describe(world, state) + " nach " + a + "?",
                            format(after, f"0{world.size}b"),
                            world.family,
                            "Eigene Schaltwelt-Referenz; Trainingsprobe",
                        )
                    )
            state = 0
            for a in solve(world):
                examples.append(
                    Example(
                        "Logik",
                        describe(world, state),
                        a,
                        world.family,
                        "Eigene Schaltwelt-Referenz; Trainingsaktion",
                    )
                )
                state = step(world, state, a)
        corpus = Corpus(base.corpus.examples + examples)
        if len(corpus.examples) > 20000:
            raise Denied("Gemeinsamer Laborkorpus überschreitet 20000 Beispiele.")
        before = evaluate(base, old_memory, valid, s, stop)
        before_transfer = evaluate(base, old_memory, transfer, s, stop)
        candidate = TextBrain(base.arch, seed=seed) if s.from_zero else base.clone()
        candidate.corpus = corpus
        training = candidate.train(
            epochs=s.updates,
            seed=seed,
            should_stop=stop,
            focus_domain="Logik",
            focus_family="switch-v1:",
        )
        after = evaluate(candidate, memory, valid, s, stop)
        after_transfer = evaluate(candidate, memory, transfer, s, stop)
        complete = (
            all(r["complete"] for r in (before, before_transfer, after, after_transfer))
            and not training["interrupted"]
        )
        sealed = None
        if complete and not stop():
            sealed = evaluate(
                candidate,
                memory,
                suite(
                    min(8, s.switch_bits + 1), "sealed", s.test_worlds, seed + 3, stop
                ),
                s,
                stop,
            )
            complete = bool(sealed["complete"]) and not stop()
        complete = complete and sealed is not None and not stop()
        if complete:
            self.model = memory
            lab.candidate = candidate
            lab.save_candidate(candidate, "switch")
        tuning = None
        if complete and sealed is not None:
            tuning = lab.tune_strategy("switch", candidate, [valid, transfer], owner_settings)
        report = {
            "strategy_comparison": tuning,
            "schema": 1,
            "seed": seed,
            "physics": "switch-v1",
            "settings": s.__dict__,
            "source": source,
            "training_worlds": len(train),
            "teaching_examples": len(examples),
            "before": before,
            "before_transfer": before_transfer,
            "training": training,
            "after": after,
            "transfer": after_transfer,
            "sealed": sealed,
            "complete": complete,
            "active_model_changed": False,
            "rule_count": len(memory.rules),
            "larger_transfer_size": min(8, s.switch_bits + 1),
        }
        atomic_write(lab.root / "switch-report.json", canonical(report))
        summary = {
            k: report[k]
            for k in (
                "seed",
                "complete",
                "rule_count",
                "active_model_changed",
                "larger_transfer_size",
            )
        }
        summary["validation_solved"] = after["solved"]
        summary["transfer_solved"] = after_transfer["solved"]
        if complete:
            history = lab.store.get_state("switch_curriculum", [])[-31:]
            history.append({"key": curriculum_key(s), "complete": True,
                            "planned": after["planned"], "solved": after["solved"]})
            lab.store.set_state("switch_curriculum", history)
            lab.settings = replace(adapt_switch_settings(s, history), plan_strategy=owner_settings.plan_strategy)
            lab.store.set_state("worldlab_settings", asdict(lab.settings))
        summary["next_switch_bits"] = lab.settings.switch_bits
        lab.store.set_state("switch_report", summary)
        lab.store.event("switch_lab", summary)
        lab.state = "switch_done" if complete else "switch_incomplete"
        return summary

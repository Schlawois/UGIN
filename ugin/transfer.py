"""Geprüfter Gewichtstransfer vom Labor ins Hauptmodell gleicher Struktur.

Keine neuen Strukturrechte, kein Import von Labordaten als freigegebene Texte.
Die Qualitätsprüfung ist eine Stichprobe, keine allgemeine Fähigkeitsgarantie.
"""

import math
import secrets
import time

from .common import Denied, atomic_write, canonical
from .textlearning import exact_audit
from .worlds import suite


def retention_allowed(before, after):
    if before["corpus_digest"] != after["corpus_digest"]:
        return False
    if not before["domain_details"] or set(before["domain_details"]) != set(
        after["domain_details"]
    ):
        return False
    for metrics in (before, after):
        for key in ("nll", "accuracy", "exact_accuracy"):
            if not math.isfinite(metrics[key]):
                return False
        for values in metrics["domain_details"].values():
            if not math.isfinite(values["nll"]) or (
                values.get("anchor_nll") is not None
                and not math.isfinite(values["anchor_nll"])
            ):
                return False
    if (
        after["nll"] > before["nll"] * 1.01 + 0.005
        or after["accuracy"] < before["accuracy"] - 0.005
        or after["exact_accuracy"] < before["exact_accuracy"]
    ):
        return False
    for name, old in before["domain_details"].items():
        new = after["domain_details"][name]
        if new["nll"] > old["nll"] * 1.03 + 0.01:
            return False
        if old.get("anchor_nll") is not None and (
            new.get("anchor_nll") is None
            or new["anchor_nll"] > old["anchor_nll"] * 1.03 + 0.01
        ):
            return False
    return True


def world_gain_allowed(before, after):
    if len(before) != 2 or len(after) != 2:
        return False
    for old, new in zip(before, after):
        if (
            not old["complete"]
            or not new["complete"]
            or old["planned"] != new["planned"]
            or old["planned"] < 2
        ):
            return False
        if (
            not 0 <= old["solved"] <= old["completed"] == old["planned"]
            or not 0 <= new["solved"] <= new["completed"] == new["planned"]
        ):
            return False
        if new["solved"] < old["solved"]:
            return False
    return (
        sum(row["solved"] for row in after) >= sum(row["solved"] for row in before) + 2
    )


def multiworld_gain_allowed(before, after):
    """Beide Weltarten und jede Größengruppe müssen erhalten bleiben."""
    expected = {"maze", "switch"}
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    if set(before) != expected or set(after) != expected:
        return False
    gain = 0
    for name in sorted(expected):
        if not isinstance(before[name], list) or not isinstance(after[name], list):
            return False
        if len(before[name]) != 2 or len(after[name]) != 2:
            return False
        for old, new in zip(before[name], after[name]):
            if not isinstance(old, dict) or not isinstance(new, dict):
                return False
            for row in (old, new):
                if (row.get("complete") is not True
                    or any(type(row.get(k)) is not int for k in ("planned", "completed", "solved"))
                    or not 0 <= row["solved"] <= row["completed"] == row["planned"]
                    or row["planned"] < 2):
                    return False
            if old["planned"] != new["planned"] or new["solved"] < old["solved"]:
                return False
            gain += new["solved"] - old["solved"]
    return gain >= 2


def transfer(lab):
    # Import zur Laufzeit verhindert zyklische Module; Referenzprüfer bleibt außen.
    from .switches import suite as switch_suite
    from .switchlab import evaluate_policy
    from .worldlab import evaluate_worlds

    learner = lab.learner
    if learner.recovery_required or not learner.allow_promotion:
        raise Denied("Übernahme durch Policy oder Wiederherstellungssperre blockiert.")
    if lab.candidate is None:
        lab.resume()
    source = lab.source_signature()
    if source != lab.candidate_source:
        raise Denied("Ausgangsmodell/-daten verändert; keine alte Laborübernahme.")
    with learner.lock:
        before_model = learner.brain.clone()
        candidate = lab.candidate.clone()
    if (
        candidate.arch != before_model.arch
        or candidate.adapters != before_model.adapters
        or candidate.domain_routes != before_model.domain_routes
        or candidate.disabled_domains != before_model.disabled_domains
    ):
        raise Denied(
            "Laborübernahme unterstützt nur gleiche Struktur. Strukturänderungen behalten den bestehenden USD-Weg."
        )
    # Keine stillen Datenimporte: Hauptkorpus und seine Widerrufslogik bleiben erhalten.
    candidate.corpus = before_model.corpus
    settings = lab.settings.validate()
    seed = secrets.randbelow(2**31)
    deadline = time.monotonic() + 180

    def stop():
        return (
            lab.stop_event.is_set()
            or learner.interrupted()
            or time.monotonic() >= deadline
        )

    before = before_model.evaluate()
    if stop():
        raise Denied("Übernahmeprüfung unterbrochen.")
    after = candidate.evaluate()
    before["exact_accuracy"] = exact_audit(
        before_model, per_domain=1, should_stop=stop
    )["accuracy"]
    after["exact_accuracy"] = exact_audit(candidate, per_domain=1, should_stop=stop)[
        "accuracy"
    ]
    after["curriculum_level"] = learner.curriculum_level
    groups = [
        suite(
            settings.size,
            "validation",
            settings.test_worlds,
            seed + index,
            settings.max_steps,
            transfer=bool(index),
            should_stop=stop,
        )
        for index in range(2)
    ]
    old_worlds, new_worlds = [], []
    for worlds in groups:
        # Beide müssen ohne Planungsheuristik gewinnen: gemessene Gewichtsleistung.
        old_worlds.append(
            evaluate_worlds(before_model, worlds, "policy", settings.max_steps, stop)
        )
        new_worlds.append(
            evaluate_worlds(candidate, worlds, "policy", settings.max_steps, stop)
        )
    switch_groups = [
        switch_suite(min(8, settings.switch_bits + index), "validation",
                     settings.test_worlds, seed + 100 + index, stop)
        for index in range(2)
    ]
    old_switch, new_switch = [], []
    for worlds in switch_groups:
        old_switch.append(evaluate_policy(before_model, worlds, settings, stop))
        new_switch.append(evaluate_policy(candidate, worlds, settings, stop))
    old_all = {"maze": old_worlds, "switch": old_switch}
    new_all = {"maze": new_worlds, "switch": new_switch}
    retained = retention_allowed(before, after)
    improved = multiworld_gain_allowed(old_all, new_all)
    accepted = retained and improved and not stop()
    report = {
        "schema": 2,
        "seed": seed,
        "source": source,
        "promoted": False,
        "retention_passed": retained,
        "world_gain_passed": improved,
        "text_before": before,
        "text_after": after,
        "world_before": old_worlds,
        "world_after": new_worlds,
        "worlds_before": old_all,
        "worlds_after": new_all,
        "evaluation_mode": "weights_only",
        "required_worlds": ["maze", "switch"],
        "sealed_used": False,
        "training_data_imported": False,
        "reason": "Kein ausreichender gemeinsamer Fortschritt, Rückschritt in einer Weltgruppe oder Vergessensprüfung nicht bestanden.",
    }
    if accepted:
        with learner.lock:
            if (
                source != lab.source_signature()
                or stop()
                or learner.stop_event.is_set()
                or lab.stop_event.is_set()
                or not learner.allow_promotion
                or learner.recovery_required
            ):
                raise Denied("Modell, Daten oder Stoppstatus vor Übernahme verändert.")
            learner.checkpoints.save(candidate, after)
            learner.brain = candidate
            learner.last_measurement = after
            learner.last_metrics = {
                "baseline": before,
                "candidate": after,
                "promoted": True,
                "source": "worldlab",
            }
        # Der vorige Hauptcheckpoint bleibt als Rückfallstand erhalten.
        path = lab.root / "candidate.json"
        if path.exists():
            atomic_write(lab.root / "previous.json", path.read_bytes())
            path.unlink()
        lab.candidate = None
        lab.candidate_source = None
        report["promoted"] = True
        report["reason"] = (
            "Gewichte nach frischen Labyrinth-/Schaltprüfungen und Fach-/Antworterhalt übernommen."
        )
    atomic_write(lab.root / "transfer-report.json", canonical(report))
    compact = {
        key: report[key]
        for key in (
            "promoted",
            "retention_passed",
            "world_gain_passed",
            "reason",
            "sealed_used",
            "training_data_imported",
        )
    }
    lab.store.set_state("worldlab_transfer", compact)
    lab.store.event("worldlab_transfer", compact)
    lab.state = "transferred" if report["promoted"] else "transfer_rejected"
    return compact

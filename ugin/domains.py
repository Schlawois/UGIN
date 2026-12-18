"""Versionierbare Fachstruktur-Experimente; nie ungeprüft produktiv anwenden."""

import functools
import math
from collections import Counter

import numpy as np

from .common import Denied


def _grams(text):
    text = " " + text.casefold() + " "
    return [text[i : i + 3] for i in range(len(text) - 2)]


@functools.lru_cache(maxsize=1)
def _curriculum_grams():
    """Character 3-grams per subject of the curriculum's train questions:
    what the core learns from (built once per process, about 5 s). The train
    chain tasks count as "Planung": a task for several experts in turn."""
    from .modeldata import ROUTING, split_for
    from .studydata import curriculum_chains, rows
    from .verbund import PLANNING

    counts: dict[str, Counter[str]] = {}
    seen = set()
    for level in range(9):  # the curriculum ends at level 8
        for row in rows(level):
            question = row["question"].split("] ", 1)[-1]  # without "[Fach] "
            if (
                row["domain"] not in (ROUTING, PLANNING)
                and split_for(row["family"]) == "train"
                and (row["domain"], question) not in seen
            ):
                seen.add((row["domain"], question))
                counts.setdefault(row["domain"], Counter()).update(_grams(question))
    for family, task, _ in curriculum_chains():
        if split_for(family) == "train":
            counts.setdefault(PLANNING, Counter()).update(_grams(task))
    return counts


def route_question(corpus, question, exclude=()):
    """The subject of a question (decision 17: the core hands it to that
    subject's expert). Naive Bayes over character 3-grams of the train
    questions of the curriculum and of the corpus, so "3+4" counts as much
    as a technical term; never learned from review answers."""
    if not question.strip():
        return {"domain": "Sprache", "method": "kein Fachbegriff erkannt", "score": 0.0}
    counts = {name: Counter(c) for name, c in _curriculum_grams().items() if name not in exclude}
    for record in corpus.examples:
        if record.split == "train":
            counts.setdefault(record.domain, Counter()).update(_grams(record.question))
    vocabulary = len(set().union(*counts.values())) or 1
    scores = {
        name: sum(
            math.log((c[g] + 1) / (sum(c.values()) + vocabulary)) for g in _grams(question)
        )
        for name, c in counts.items()
    }
    best = max(scores, key=lambda name: scores[name])
    return {
        "domain": best,
        "method": "Zeichenfolgen-Profil der Trainingsfragen (Lehrplan und Korpus), kein neuronales Verstehen",
        "score": scores[best],
    }


def domain_candidate(brain, operation, names, target=None):
    if (
        operation not in ("disable", "restore", "merge", "split", "remove")
        or not isinstance(names, list)
        or not 1 <= len(names) <= 4
    ):
        raise Denied("Ungültige Fachstrukturänderung.")
    if any(not isinstance(n, str) or not 1 <= len(n) <= 80 for n in names):
        raise Denied("Ungültiger Fachname.")
    if len(set(names)) != len(names):
        raise Denied("Fachnamen dürfen nicht doppelt vorkommen.")
    candidate = brain.clone()
    if operation == "remove":
        if len(names) != 1 or names[0] not in candidate.adapters or target is not None:
            raise Denied("Genau ein vorhandener Fachadapter darf entfernt werden.")
        name = names[0]
        key = candidate.adapters.pop(name)["key"]
        for part in ("_a", "_b"):
            for table in (
                candidate.weights,
                candidate.m,
                candidate.v,
                candidate.optimizer_steps,
            ):
                table.pop(key + part, None)
        candidate.disabled_domains.discard(name)
        candidate.domain_routes = {
            source: destination
            for source, destination in candidate.domain_routes.items()
            if source != name and destination != name
        }
    elif operation in ("disable", "restore"):
        if len(names) != 1 or names[0] not in candidate.adapters:
            raise Denied("Genau ein vorhandener Fachadapter erforderlich.")
        if operation == "disable":
            candidate.disabled_domains.add(names[0])
        else:
            candidate.disabled_domains.discard(names[0])
            candidate.domain_routes.pop(names[0], None)
    elif operation == "merge":
        if (
            len(names) < 2
            or any(n not in candidate.adapters for n in names)
            or target in names
            or not isinstance(target, str)
        ):
            raise Denied(
                "Zusammenlegung benötigt vorhandene Adapter und einen neuen Zielnamen."
            )
        if target in candidate.adapters:
            raise Denied("Zieladapter existiert bereits.")
        rank = min(candidate.adapters[n]["rank"] for n in names)
        candidate.add_adapter(target, rank)
        target_key = candidate.adapters[target]["key"]
        candidate.weights[target_key + "_a"][:] = np.mean(
            [
                candidate.weights[candidate.adapters[n]["key"] + "_a"][:, :rank]
                for n in names
            ],
            axis=0,
        )
        candidate.weights[target_key + "_b"][:] = np.mean(
            [
                candidate.weights[candidate.adapters[n]["key"] + "_b"][:rank]
                for n in names
            ],
            axis=0,
        )
        for name in names:
            candidate.domain_routes[name] = target
    else:
        if (
            len(names) != 1
            or names[0] not in candidate.adapters
            or not isinstance(target, list)
            or not 2 <= len(target) <= 4
        ):
            raise Denied(
                "Aufteilung benötigt einen vorhandenen Adapter und 2–4 neue Fachnamen."
            )
        if any(
            not isinstance(name, str) or not 1 <= len(name) <= 80 for name in target
        ) or len(set(target)) != len(target):
            raise Denied("Ungültige neue Teilfachnamen.")
        source = candidate.adapters[names[0]]
        for name in target:
            if name in candidate.adapters or not all(
                candidate.corpus.select(split, [name])
                for split in ("train", "validation")
            ):
                raise Denied(
                    "Neue Teilfächer benötigen eigene freigegebene Trainings-/Prüfbeispiele."
                )
            candidate.add_adapter(name, source["rank"])
            key = candidate.adapters[name]["key"]
            for part in ("a", "b"):
                candidate.weights[key + "_" + part][:] = candidate.weights[
                    source["key"] + "_" + part
                ]
    return candidate

"""Gemeinsame Textgewichte plus übertragbares Erfahrungsmodell für Textwelten.

Erfahrungsregeln werden aus beobachteten Trainingsübergängen gelernt. Keine
Referenzphysik beim Vorhersagen, keine Hostaktionen. Die Merkmalswahl ist eine
handgeschriebene Induktionsannahme, kein universelles Weltverständnis.
"""

import hashlib
from collections import Counter

import numpy as np

from .common import Denied
from .textbrain import BOS, encode, prefix
from .worlds import describe, step


def features(world, state, action):
    if not isinstance(action, str) or len(action) != 1 or action not in "NSEWTO":
        raise Denied("Unbekannte Weltaktion.")
    p, held, opened = state
    mask = int(world.masks[p], 16)
    directions = {"N": (-1, 0, 1), "S": (1, 0, 2), "E": (0, 1, 4), "W": (0, -1, 8)}
    if action in directions:
        dy, dx, bit = directions[action]
        target = p + dy * world.size + dx
        passage = int(bool(mask & bit))
        door = int({p, target} == set(world.door))
        # Keine Ziel-/Kartenkennung: gleiche lokale Situationen übertragen sich.
        return (action, passage, door, held, opened)
    return (action, int(p == world.key), int(p in world.door), held, opened)


class ObservationModel:
    def __init__(self, min_support=2):
        if type(min_support) is not int or not 2 <= min_support <= 16:
            raise Denied("Erfahrungsstütze muss 2–16 betragen.")
        self.min_support = min_support
        self.table = {}
        self.families = set()
        self.queries = self.hits = 0

    def learn(self, world, before, action, after):
        world.validate()
        if world.split != "train" or world.task not in (1, 2, 4):
            raise Denied(
                "Nur Trainingswelten mit Einzelzielen liefern Erfahrungsregeln."
            )
        if step(world, before, action) != tuple(after):
            raise Denied("Lernübergang widerspricht der Referenzphysik.")
        key = features(world, before, action)
        y, x = divmod(before[0], world.size)
        ny, nx = divmod(after[0], world.size)
        effect = (ny - y, nx - x, after[1], after[2])
        if key not in self.table and len(self.table) >= 2048:
            return
        self.table.setdefault(key, Counter())[effect] += 1
        if len(self.families) < 4096:
            self.families.add(world.family)

    def predict(self, world, state, action):
        self.queries += 1
        votes = self.table.get(features(world, state, action))
        if not votes or len(votes) != 1:
            return None
        effect, count = next(iter(votes.items()))
        if count < self.min_support:
            return None
        y, x = divmod(state[0], world.size)
        dy, dx, held, opened = effect
        y, x = y + dy, x + dx
        if not (0 <= y < world.size and 0 <= x < world.size):
            return None
        self.hits += 1
        return (y * world.size + x, held, opened)

    def summary(self):
        return {
            "patterns": len(self.table),
            "training_families": len(self.families),
            "min_support": self.min_support,
            "kind": "Erfahrungszählmodell mit handgewählten lokalen Merkmalen",
        }

    def serialize(self):
        return {
            "schema": 1,
            "min_support": self.min_support,
            "families": sorted(self.families),
            "rows": [
                {
                    "features": list(key),
                    "effects": [
                        list(effect) + [count]
                        for effect, count in sorted(votes.items())
                    ],
                }
                for key, votes in sorted(self.table.items())
            ],
        }

    @classmethod
    def load(cls, data):
        if (
            not isinstance(data, dict)
            or set(data) != {"schema", "min_support", "families", "rows"}
            or data.get("schema") != 1
            or not isinstance(data.get("rows"), list)
            or len(data["rows"]) > 2048
            or not isinstance(data.get("families"), list)
            or len(data["families"]) > 4096
        ):
            raise Denied("Ungültiges Erfahrungsmodell.")
        result = cls(data["min_support"])
        for family in data["families"]:
            if (
                not isinstance(family, str)
                or not family.startswith("world-v1:")
                or len(family) != 73
                or any(c not in "0123456789abcdef" for c in family[9:])
            ):
                raise Denied("Ungültige Erfahrungsfamilie.")
            bucket = (
                int(
                    hashlib.sha256(("ugin-text-v2:" + family).encode()).hexdigest()[:8],
                    16,
                )
                % 10
            )
            if bucket >= 6:
                raise Denied("Prüffamilie im Erfahrungsmodell.")
            result.families.add(family)
        for row in data["rows"]:
            if not isinstance(row, dict) or set(row) != {"features", "effects"}:
                raise Denied("Ungültige Erfahrungszeile.")
            key = row.get("features")
            effects = row.get("effects")
            if (
                not isinstance(key, list)
                or len(key) != 5
                or key[0] not in ("N", "S", "E", "W", "T", "O")
                or any(type(v) is not int or v not in (0, 1) for v in key[1:])
                or not isinstance(effects, list)
                or not 1 <= len(effects) <= 36
            ):
                raise Denied("Ungültige Erfahrungsmerkmale.")
            votes: Counter[tuple[int, int, int, int]] = Counter()
            for values in effects:
                if (
                    not isinstance(values, list)
                    or len(values) != 5
                    or any(type(v) is not int for v in values)
                    or not -1 <= values[0] <= 1
                    or not -1 <= values[1] <= 1
                    or abs(values[0]) + abs(values[1]) > 1
                    or values[2] not in (0, 1)
                    or values[3] not in (0, 1)
                    or not 1 <= values[4] <= 10**9
                ):
                    raise Denied("Ungültiger Erfahrungseffekt.")
                votes[tuple(values[:4])] = values[4]
            if tuple(key) in result.table:
                raise Denied("Doppelter Erfahrungsschlüssel.")
            result.table[tuple(key)] = votes
        return result


def constrained_prediction(model, world, state, action, stop=lambda: False):
    """Derselbe Transformer, gültiges Zustandsschema als Ausgabebeschränkung.

    Erzwingt nur Syntax/Wertebereiche, keine richtige Physik.
    """
    prompt = prefix(describe(world, state) + " nach " + action + "?", "Forschung")
    tokens = [BOS] + encode(prompt)
    if len(tokens) + 8 > model.arch.context:
        raise Denied("Zustandsausgabe passt nicht in den Modellkontext.")
    candidates = [
        f"{p},{held},{opened}"
        for p in range(world.size**2)
        for held in (0, 1)
        for opened in (0, 1)
    ]
    produced = ""
    for _ in range(8):
        if stop():
            return None
        remaining = [s for s in candidates if s.startswith(produced)]
        if produced in remaining and all(len(s) == len(produced) for s in remaining):
            return tuple(map(int, produced.split(",")))
        allowed = {s[len(produced)] for s in remaining if len(s) > len(produced)}
        logits = model.forward(np.asarray([tokens]), ["Forschung"])[0, -1]
        character = max(sorted(allowed), key=lambda c: float(logits[ord(c)]))
        produced += character
        tokens.append(ord(character))
    return None

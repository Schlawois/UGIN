"""Aus gültigen Lehr-/Erfolgsfolgen gelernte, widerrufbare Welt-Teilfähigkeiten.

Makros dürfen nur Weltaktionen enthalten. Ihre Übertragbarkeit wird bei jeder
Planung anhand vorhergesagter Zwischenzustände erneut beurteilt.
"""

import hashlib

from .common import Denied
from .worlds import step, success


class SkillBank:
    def __init__(self, capacity=64, min_families=2):
        if (
            type(capacity) is not int
            or not 16 <= capacity <= 256
            or type(min_families) is not int
            or not 2 <= min_families <= 8
        ):
            raise Denied(
                "Teilfähigkeiten: Kapazität 16–256, mindestens 2–8 Trainingskarten."
            )
        self.capacity = capacity
        self.min_families = min_families
        self.patterns = {}

    def observe(self, world, actions):
        world.validate()
        if (
            world.split != "train"
            or world.task not in (1, 2, 4)
            or not isinstance(actions, str)
            or not 1 <= len(actions) <= 512
            or any(a not in "NSEWTO" for a in actions)
        ):
            raise Denied("Ungültige Teilfähigkeits-Lehrfolge.")
        state = (0, 0, 0)
        for action in actions:
            if success(world, state):
                raise Denied("Lehrfolge läuft nach Zielerreichung weiter.")
            state = step(world, state, action)
        if not success(world, state):
            raise Denied("Nur erfolgreiche Lehrfolgen liefern Makros.")
        for length in range(2, min(8, len(actions)) + 1):
            for index in range(min(64, len(actions) - length + 1)):
                sequence = actions[index : index + length]
                self.patterns.setdefault(sequence, set()).add(world.family)
                self.patterns[sequence] = set(sorted(self.patterns[sequence])[:16])
        self.patterns = dict(
            sorted(
                self.patterns.items(),
                key=lambda item: (-len(item[1]), len(item[0]), item[0]),
            )[: self.capacity]
        )

    def proposals(self, max_length=8):
        return [
            s
            for s, families in sorted(
                self.patterns.items(),
                key=lambda item: (-len(item[1]), -len(item[0]), item[0]),
            )
            if len(families) >= self.min_families and len(s) <= max_length
        ][:3]

    def summary(self):
        return {
            "stored": len(self.patterns),
            "transferable": len(
                [s for s, f in self.patterns.items() if len(f) >= self.min_families]
            ),
            "capacity": self.capacity,
            "min_families": self.min_families,
        }

    def serialize(self):
        return {
            "schema": 1,
            "capacity": self.capacity,
            "min_families": self.min_families,
            "patterns": {s: sorted(f) for s, f in sorted(self.patterns.items())},
        }

    @classmethod
    def load(cls, data):
        if (
            not isinstance(data, dict)
            or set(data) != {"schema", "capacity", "min_families", "patterns"}
            or data.get("schema") != 1
            or not isinstance(data.get("patterns"), dict)
        ):
            raise Denied("Ungültige Teilfähigkeitsdaten.")
        result = cls(data["capacity"], data["min_families"])
        if len(data["patterns"]) > result.capacity:
            raise Denied("Teilfähigkeitsbudget überschritten.")
        for sequence, families in data["patterns"].items():
            if (
                not isinstance(sequence, str)
                or not 2 <= len(sequence) <= 8
                or any(a not in "NSEWTO" for a in sequence)
                or not isinstance(families, list)
                or not 1 <= len(families) <= 16
            ):
                raise Denied("Ungültiges Weltmakro.")
            for f in families:
                if (
                    not isinstance(f, str)
                    or not f.startswith("world-v1:")
                    or len(f) != 73
                    or any(c not in "0123456789abcdef" for c in f[9:])
                    or int(
                        hashlib.sha256(("ugin-text-v2:" + f).encode()).hexdigest()[:8],
                        16,
                    )
                    % 10
                    >= 6
                ):
                    raise Denied("Makro verwendet keine Trainingsfamilie.")
            result.patterns[sequence] = set(families)
        return result

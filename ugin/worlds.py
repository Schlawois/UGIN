"""Deterministische Textwelten und Referenzphysik. Keine Host-Aktionen.

Dieser Prüfer gehört nicht zu den vom Modell veränderlichen Modulen.
Train/Validation/Sealed werden nach vollständiger Kartentopologie getrennt.
"""

import hashlib
import random
import time
from collections import deque
from dataclasses import dataclass

from .common import Denied, digest

ACTIONS = "NSEWTO"
MOVES = {"N": (-1, 0, 1), "S": (1, 0, 2), "E": (0, 1, 4), "W": (0, -1, 8)}


@dataclass(frozen=True)
class World:
    size: int
    masks: str
    goal: int
    key: int
    door: tuple[int, int]
    task: int
    seed: int

    @property
    def family(self):
        return "world-v1:" + digest({"size": self.size, "map": self.masks})

    @property
    def split(self):
        bucket = (
            int(
                hashlib.sha256(("ugin-text-v2:" + self.family).encode()).hexdigest()[
                    :8
                ],
                16,
            )
            % 10
        )
        return "train" if bucket < 6 else ("validation" if bucket < 8 else "sealed")

    def validate(self):
        if (
            type(self.size) is not int
            or not 3 <= self.size <= 12
            or not isinstance(self.masks, str)
            or len(self.masks) != self.size**2
            or any(c not in "0123456789abcdef" for c in self.masks)
        ):
            raise Denied("Weltbudget: 3–12 Zellen je Seite, gültige Hex-Karte.")
        if (
            not isinstance(self.door, tuple)
            or len(self.door) != 2
            or any(
                type(v) is not int or not 0 <= v < self.size**2
                for v in (self.goal, self.key, *self.door)
            )
            or type(self.task) is not int
            or not 1 <= self.task <= 7
        ):
            raise Denied("Ungültige Weltobjekte oder Aufgabenmaske.")
        for position in range(self.size**2):
            for action, (dy, dx, bit) in MOVES.items():
                if int(self.masks[position], 16) & bit:
                    y, x = divmod(position, self.size)
                    y, x = y + dy, x + dx
                    if not 0 <= y < self.size or not 0 <= x < self.size:
                        raise Denied("Kartenkante zeigt aus der Welt.")
                    inverse = {"N": 2, "S": 1, "E": 8, "W": 4}[action]
                    if not int(self.masks[y * self.size + x], 16) & inverse:
                        raise Denied("Kartenverbindungen müssen symmetrisch sein.")
        if self.door[1] not in neighbours(self, self.door[0], ignore_door=True):
            raise Denied("Tür muss auf einer Kartenverbindung liegen.")
        return self


def neighbours(world, position, ignore_door=False):
    result = []
    for dy, dx, bit in MOVES.values():
        if int(world.masks[position], 16) & bit:
            target = position + dy * world.size + dx
            if ignore_door or {position, target} != set(world.door):
                result.append(target)
    return result


def generate(size, seed, task=1):
    if (
        type(size) is not int
        or not 3 <= size <= 12
        or type(seed) is not int
        or not 0 <= seed < 2**63
        or type(task) is not int
        or not 1 <= task <= 7
    ):
        raise Denied("Ungültige Weltgröße, Seed oder Aufgabe.")
    rng = random.Random(seed)
    edges = []
    for p in range(size * size):
        y, x = divmod(p, size)
        if y + 1 < size:
            edges.append((p, p + size, 2, 1))
        if x + 1 < size:
            edges.append((p, p + 1, 4, 8))
    rng.shuffle(edges)
    parent = list(range(size * size))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    masks = [0] * (size * size)
    tree = []
    for a, b, ab, ba in edges:
        x, y = find(a), find(b)
        if x != y:
            parent[x] = y
            masks[a] |= ab
            masks[b] |= ba
            tree.append((a, b))
    door = rng.choice(tree)
    world = World(
        size,
        "".join(format(v, "x") for v in masks),
        rng.randrange(1, size * size),
        0,
        door,
        task,
        seed,
    )
    reachable = {0}
    todo = [0]
    while todo:
        for n in neighbours(world, todo.pop()):
            if n not in reachable:
                reachable.add(n)
                todo.append(n)
    # Schlüssel ist ohne vorheriges Öffnen der Tür erreichbar.
    candidates = sorted(reachable - {0}) or [0]
    return World(
        size, world.masks, world.goal, rng.choice(candidates), door, task, seed
    ).validate()


def success(world, state):
    position, held, opened = state
    return (
        (not world.task & 1 or position == world.goal)
        and (not world.task & 2 or held == 1)
        and (not world.task & 4 or opened == 1)
    )


def step(world, state, action):
    if not isinstance(action, str) or action not in ACTIONS or len(action) != 1:
        raise Denied("Nur N,S,E,W,T (nehmen),O (öffnen) sind Weltaktionen.")
    position, held, opened = state
    if (
        any(type(v) is not int for v in state)
        or not 0 <= position < world.size**2
        or held not in (0, 1)
        or opened not in (0, 1)
    ):
        raise Denied("Ungültiger Weltzustand.")
    if action in MOVES:
        dy, dx, bit = MOVES[action]
        if int(world.masks[position], 16) & bit:
            target = position + dy * world.size + dx
            if opened or {position, target} != set(world.door):
                position = target
    elif action == "T" and position == world.key:
        held = 1
    elif action == "O" and held and position in world.door:
        opened = 1
    return (position, held, opened)


def solve(world, initial=(0, 0, 0), budget=4096):
    """BFS-Referenz, ausschließlich Lehrdaten/Referenztests; nie Modellaktion."""
    queue = deque([initial])
    previous = {initial: None}
    via: dict[tuple[int, int, int], str] = {}
    while queue and len(previous) <= budget:
        state = queue.popleft()
        if success(world, state):
            result = []
            while previous[state] is not None:
                result.append(via[state])
                state = previous[state]
            return list(reversed(result))
        for action in ACTIONS:
            new = step(world, state, action)
            if new not in previous:
                previous[new] = state
                via[new] = action
                queue.append(new)
    raise Denied("Keine Referenzlösung im Suchbudget.")


def describe(world, state, style=0):
    words = [
        name
        for bit, name in ((1, "Ziel"), (2, "Schluessel"), (4, "Tuer"))
        if world.task & bit
    ]
    task = "+".join(words) if style == 0 else " und ".join(words)
    p, i, o = state
    return f"n{world.size}:{world.masks} p{p} z{world.goal} k{world.key} d{world.door[0]}-{world.door[1]} i{i} o{o};{task}>"


def suite(
    size, split, count, seed, max_steps=64, transfer=False, should_stop=lambda: False
):
    if (
        split not in ("train", "validation", "sealed")
        or type(count) is not int
        or not 1 <= count <= 64
        or type(max_steps) is not int
        or not 4 <= max_steps <= 512
    ):
        raise Denied("Ungültiges Welt-Prüfbudget.")
    rng = random.Random(seed)
    worlds = []
    seen = set()
    deadline = time.monotonic() + 10
    for _ in range(10000):
        if should_stop():
            raise Denied("Weltgenerierung gestoppt.")
        if time.monotonic() > deadline:
            break
        task = rng.choice((3, 5, 6, 7) if transfer else (1, 2, 4))
        world = generate(size, rng.randrange(2**63), task)
        if world.split != split or world.family in seen:
            continue
        if len(solve(world)) > max_steps:
            continue
        seen.add(world.family)
        worlds.append(world)
        if len(worlds) == count:
            return worlds
    raise Denied(
        "Zu wenige unterschiedliche lösbare Karten für dieses Budget. Anzahl/Größe/Schrittlimit anpassen."
    )


def training_examples(worlds):
    from .corpus import Example

    rows = []
    for world in worlds:
        if world.split != "train" or world.task not in (1, 2, 4):
            raise Denied(
                "Prüfwelten und zurückgehaltene Kombinationen sind keine Lehrdaten."
            )
        state = (0, 0, 0)
        for index, action in enumerate(solve(world)):
            question = describe(world, state, index % 2)
            rows.append(
                Example(
                    "Forschung",
                    question,
                    action,
                    world.family,
                    "Exakte eigene Textwelt-Referenz v1; Planungsaktion",
                )
            )
            if index % 3 == 0:
                for probe in ACTIONS:
                    target = step(world, state, probe)
                    rows.append(
                        Example(
                            "Forschung",
                            question + " nach " + probe + "?",
                            ",".join(map(str, target)),
                            world.family,
                            "Exakte eigene Textwelt-Referenz v1; Zustandsvorhersage",
                        )
                    )
            state = step(world, state, action)
            if len(rows) > 8000:
                raise Denied("Lehrdatenbudget: maximal 8000 Weltbeispiele je Runde.")
    return rows

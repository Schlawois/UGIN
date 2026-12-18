"""Unabhängige Schaltwelt-Referenz: andere Physik als Navigation, keine Hostaktionen."""

import hashlib
import random
from collections import deque
from dataclasses import dataclass

from .common import Denied, digest


@dataclass(frozen=True)
class SwitchWorld:
    columns: tuple[int, ...]
    goal: int
    seed: int

    @property
    def size(self):
        return len(self.columns)

    @property
    def family(self):
        return "switch-v1:" + digest({"columns": self.columns})

    @property
    def split(self):
        n = (
            int(
                hashlib.sha256(("ugin-text-v2:" + self.family).encode()).hexdigest()[
                    :8
                ],
                16,
            )
            % 10
        )
        return "train" if n < 6 else ("validation" if n < 8 else "sealed")

    def validate(self):
        if (
            not isinstance(self.columns, tuple)
            or not 3 <= len(self.columns) <= 8
            or any(
                type(c) is not int or not 1 <= c < 2**self.size for c in self.columns
            )
            or type(self.goal) is not int
            or not 1 <= self.goal < 2**self.size
        ):
            raise Denied("Ungültige Schaltwelt.")
        # Volle Basis stellt Erreichbarkeit aller Ziele sicher.
        basis: dict[int, int] = {}
        for value in self.columns:
            while value:
                bit = value.bit_length() - 1
                if bit in basis:
                    value ^= basis[bit]
                else:
                    basis[bit] = value
                    break
        if len(basis) != self.size:
            raise Denied("Schaltwelt besitzt keine unabhängige Basis.")
        return self


def generate(size, seed):
    if (
        type(size) is not int
        or not 3 <= size <= 8
        or type(seed) is not int
        or not 0 <= seed < 2**63
    ):
        raise Denied("Schaltwelt: Größe 3–8 und gültiger Seed erforderlich.")
    rng = random.Random(seed)
    columns = [(1 << i) | rng.getrandbits(i) for i in range(size)]
    rng.shuffle(columns)
    return SwitchWorld(tuple(columns), rng.randrange(1, 2**size), seed).validate()


def step(world, state, action):
    if (
        type(state) is not int
        or not 0 <= state < 2**world.size
        or not isinstance(action, str)
        or len(action) != 1
        or action not in "01234567"[: world.size]
    ):
        raise Denied("Ungültige Schaltaktion.")
    return state ^ world.columns[int(action)]


def describe(world, state):
    return (
        f"Schalter:{world.size};Kopplung:"
        + ",".join(format(c, "x") for c in world.columns)
        + f";Zustand:{state:0{world.size}b};Ziel:{world.goal:0{world.size}b}>"
    )


def solve(world):
    todo = deque([(0, "")])
    seen = {0}
    while todo:
        state, path = todo.popleft()
        if state == world.goal:
            return path
        for action in "01234567"[: world.size]:
            new = step(world, state, action)
            if new not in seen:
                seen.add(new)
                todo.append((new, path + action))
    raise Denied("Keine Schaltlösung.")


def suite(size, split, count, seed, stop=lambda: False):
    if split not in ("train", "validation", "sealed") or not 1 <= count <= 32:
        raise Denied("Ungültige Schaltprüfgruppe.")
    result = []
    seen = set()
    rng = random.Random(seed)
    for _ in range(10000):
        if stop():
            raise Denied("Schaltweltgenerierung gestoppt.")
        world = generate(size, rng.randrange(2**63))
        if world.split == split and world.family not in seen:
            seen.add(world.family)
            result.append(world)
            if len(result) == count:
                return result
    raise Denied("Nicht genug unabhängige Schaltkarten im Generierungsbudget.")

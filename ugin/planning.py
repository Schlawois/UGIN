"""Budgetierte Suche ausschließlich über Vorhersagen eines gelernten Weltmodells.

Keine Referenzphysik, kein Suchorakel und keine Hostaktionen. Zielbewertung und
Zyklusvermeidung sind explizite Heuristiken, kein erlerntes allgemeines Denken.
"""

import heapq
import itertools
from dataclasses import dataclass
from typing import Any

from .common import Denied


@dataclass(frozen=True)
class SearchLimits:
    depth: int = 3
    width: int = 2
    nodes: int = 24
    strategy: str = "beam"

    def validate(self):
        if any(
            type(v) is not int for v in (self.depth, self.width, self.nodes)
        ) or not (
            1 <= self.depth <= 8 and 1 <= self.width <= 4 and 1 <= self.nodes <= 128
        ):
            raise Denied("Planungsbudget: Tiefe 1–8, Breite 1–4, Vorhersagen 1–128.")
        if self.strategy not in ("beam", "frontier"):
            raise Denied("Unbekannte Suchstrategie.")
        return self


def search(
    state, rank, predict, value, limits, visits=None, stop=lambda: False, macros=None, goal=None
):
    """Liefert erste Aktion/Vorhersage und einen prüfbaren Suchbericht.

    Nur die erste Aktion wird ausgeführt, danach wird anhand der tatsächlichen
    neuen Beobachtung erneut geplant. Vergangene Episoden werden nicht abgefragt.
    """
    limits.validate()
    if limits.strategy == "frontier":
        return frontier_search(state, rank, predict, value, limits, visits, stop, macros, goal)
    visits = visits or {}
    # Zustand, Aktionsfolge, erste Vorhersage, Pfadzustände, aufsummierte Strafe.
    beam: list[tuple[Any, tuple[str, ...], Any, frozenset[Any], float]] = [
        (state, (), None, frozenset((state,)), 0.0)
    ]
    if stop():
        return (
            None,
            None,
            {"nodes": 0, "depth": 0, "path": "", "fallback": True, "interrupted": True},
        )
    best = None
    used = 0
    reached = 0
    for level in range(limits.depth):
        expanded = []
        for current, path, first, seen, penalty in beam:
            if stop() or used >= limits.nodes:
                break
            if len(path) >= limits.depth:
                continue
            ordered = list(rank(current))
            ordered.sort(key=lambda a: visits.get((current, a), 0))
            if macros is not None:
                choices = macros(limits.depth - len(path))
                ordered = ordered[:1] + choices[:1] + ordered[1:]
            for option in ordered[: limits.width]:
                if stop() or used >= limits.nodes:
                    break
                new_state, next_path, next_seen = current, path, seen
                next_first, next_penalty = first, penalty
                valid = True
                for action in option:
                    if stop() or used >= limits.nodes or len(next_path) >= limits.depth:
                        valid = False
                        break
                    used += 1
                    predicted = predict(new_state, action)
                    if predicted is None or predicted in next_seen:
                        valid = False
                        break
                    if not next_path:
                        next_first = predicted
                    next_penalty += 0.15 * visits.get((new_state, action), 0)
                    next_path = next_path + (action,)
                    next_seen = next_seen | {predicted}
                    new_state = predicted
                if not valid:
                    continue
                score = value(new_state) - 0.02 * len(next_path) - next_penalty
                node = (new_state, next_path, next_first, next_seen, next_penalty)
                expanded.append((score, node))
                if best is None or score > best[0]:
                    best = (score, node)
                reached = max(reached, len(next_path))
        if not expanded or stop() or used >= limits.nodes:
            break
        expanded.sort(key=lambda item: item[0], reverse=True)
        beam = [node for _, node in expanded[: limits.width]]
    if best is None:
        ordered = list(rank(state))
        action = min(ordered, key=lambda a: visits.get((state, a), 0))
        return (
            action,
            None,
            {"nodes": used, "depth": reached, "path": action, "fallback": True},
        )
    _, (_, path, predicted, _, _) = best
    return (
        path[0],
        predicted,
        {"nodes": used, "depth": reached, "path": "".join(path), "fallback": False},
    )


def frontier_search(state, rank, predict, value, limits, visits, stop, macros, goal):
    """Offene Prioritätsfront statt Abschneiden nach jeder Suchtiefe.

    Kürzere günstigere Zustandswege dominieren längere; alle Vorhersagen zählen
    zum selben Budget, auch verworfene und einzelne Makroschritte.
    """
    visits = visits or {}
    order = itertools.count()
    queue: list[tuple[float, int, Any, tuple[str, ...], Any, frozenset[Any], float]] = [
        (0.0, next(order), state, (), None, frozenset((state,)), 0.0)
    ]
    costs = {state: 0.0}
    best = None
    used = reached = 0
    while queue and used < limits.nodes and not stop():
        _, _, current, path, first, seen, penalty = heapq.heappop(queue)
        if len(path) >= limits.depth or len(path) + penalty > costs[current]:
            continue
        ordered = list(rank(current))
        ordered.sort(key=lambda a: visits.get((current, a), 0))
        if macros is not None:
            ordered = ordered[:1] + macros(limits.depth - len(path))[:1] + ordered[1:]
        for option in ordered[:limits.width]:
            new_state, next_path, next_seen = current, path, seen
            next_first, next_penalty = first, penalty
            valid = True
            for action in option:
                if stop() or used >= limits.nodes or len(next_path) >= limits.depth:
                    valid = False
                    break
                used += 1
                predicted = predict(new_state, action)
                if predicted is None or predicted in next_seen:
                    valid = False
                    break
                if not next_path:
                    next_first = predicted
                next_penalty += .15 * visits.get((new_state, action), 0)
                next_path += (action,)
                next_seen = next_seen | {predicted}
                new_state = predicted
            if not valid:
                continue
            reached = max(reached, len(next_path))
            score = value(new_state) - .02 * len(next_path) - next_penalty
            node = (new_state, next_path, next_first, next_seen, next_penalty)
            if best is None or score > best[0]:
                best = (score, node)
            if goal is not None and goal(new_state):
                return next_path[0], next_first, {"nodes": used, "depth": reached,
                    "path": "".join(next_path), "fallback": False, "goal_predicted": True}
            cost = len(next_path) + next_penalty
            if cost < costs.get(new_state, float("inf")):
                costs[new_state] = cost
                heapq.heappush(queue, (-score, next(order), *node))
    if stop():
        return None, None, {"nodes": used, "depth": reached, "path": "", "fallback": True, "interrupted": True}
    if best is None:
        ordered = list(rank(state))
        action = min(ordered, key=lambda a: visits.get((state, a), 0))
        return action, None, {"nodes": used, "depth": reached, "path": action, "fallback": True}
    _, (_, path, first, _, _) = best
    return path[0], first, {"nodes": used, "depth": reached, "path": "".join(path), "fallback": False, "goal_predicted": False}

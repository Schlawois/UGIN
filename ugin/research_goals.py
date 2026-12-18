"""Learned allocation among owner-bounded research tasks, not unrestricted goals."""

import math


class GoalPolicy:
    def __init__(self, goals):
        if not goals or len(goals) > 32 or len(set(goals)) != len(goals):
            raise ValueError("Provide 1–32 distinct owner-authorized goals")
        self.history: dict[str, list[float]] = {goal: [] for goal in goals}

    def observe(self, goal, solved, total):
        if (
            goal not in self.history
            or type(solved) is not int
            or type(total) is not int
            or not 0 <= solved <= total
            or total <= 0
        ):
            raise ValueError("Invalid measured goal outcome")
        self.history[goal].append(solved / total)

    def choose(self):
        total = sum(map(len, self.history.values()))
        scores = {}
        for goal, values in self.history.items():
            if not values:
                return goal
            # Reward improvement, while preserving exploration and preferring unfinished tasks.
            progress = max(0.0, values[-1] - values[-2]) if len(values) > 1 else 0.0
            scores[goal] = (
                progress
                + 0.25 * (1 - values[-1])
                + math.sqrt(2 * math.log(total + 1) / len(values))
            )
        return max(scores, key=lambda goal: scores[goal])

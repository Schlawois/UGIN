"""Trainierbarer Schutzsensor als Forschungsmodul, ohne Berechtigungsautorität.

Lernt an synthetischen Merkmalsvektoren. Kein Malware-Detektor und kein Ersatz
für USD, Dateirechte oder einen echten Virenscanner.
"""

import numpy as np

FEATURES = (
    "replay",
    "falsche_sitzung",
    "integritätsabweichung",
    "pfadverletzung",
    "zu_groß",
    "unbekanntes_format",
)


class Defender:
    def __init__(self, seed=61):
        self.weights = np.random.default_rng(seed).normal(0, 0.1, len(FEATURES))
        self.bias = 0.0

    def score(self, x):
        return 1 / (
            1 + np.exp(-np.clip(np.asarray(x) @ self.weights + self.bias, -30, 30))
        )

    def train(self, x, y, epochs=120):
        for _ in range(epochs):
            error = self.score(x) - y
            self.weights -= 0.4 * (x.T @ error) / len(x)
            self.bias -= 0.4 * float(error.mean())

    @staticmethod
    def experiment():
        rng = np.random.default_rng(483)
        x = rng.integers(0, 2, size=(320, len(FEATURES))).astype(float)
        x[:50] = 0
        y = (x[:, :4].sum(axis=1) > 0).astype(float)
        # Prüfvektoren sind separate Kombinationen mit kontinuierlicher Variation.
        xv = rng.uniform(0, 0.1, (128, len(FEATURES)))
        yv = np.zeros(128)
        for i in range(64):
            xv[i, i % 4] = rng.uniform(0.9, 1)
            yv[i] = 1
        model = Defender()
        before = float(((model.score(xv) >= 0.5) == yv).mean())
        model.train(x, y)
        after = float(((model.score(xv) >= 0.5) == yv).mean())
        return {
            "before": before,
            "after": after,
            "train_examples": len(x),
            "test_examples": len(xv),
            "weights": model.weights.tolist(),
            "bias": model.bias,
            "limits": "Synthetischer trainierbarer Schutzsensor; keine reale Angriffs-/Malwareerkennungsleistung nachgewiesen. Keine Änderung produktiver Schutzregeln.",
        }

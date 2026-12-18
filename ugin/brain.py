"""Ein eigenes gemeinsames neuronales Netz, ausschließlich zufällige Anfangsgewichte.

Bewusst kleines MLP statt eines vorgetäuschten Sprachmodells: Zwei gemeinsame
Repräsentationsschichten, eine gemeinsame Ausgabe für sechs numerisch kodierte
Aufgabenfamilien. Fachkennungen sind Eingaben, keine isolierten Einzelmodelle.
"""

import copy
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np

from .common import Denied, atomic_write, canonical, read_json

DOMAINS = ["Mathematik", "Physik", "Programmierung", "Sprache", "Logik", "Forschung"]
ARCH = (8, 64, 64, 19)
TASK_VERSION = 1


def task_label(domain, a, b):
    if domain < 3:
        # Addition; Physik: zwei Wegstrecken; Programmierung: zwei Listenlängen.
        return a + b
    if domain == 3:
        # Kontrolliertes Symbolverständnis kleiner/gleich/größer (0/1/2).
        return 0 if a < b else (1 if a == b else 2)
    if domain == 4:
        return int(a >= 5 and b >= 5)
    # Forschung ist hier NUR eine synthetische Evidenzzählaufgabe, kein Forscher.
    return min(a, b)


def features(domain, a, b):
    if domain not in range(6) or a not in range(10) or b not in range(10):
        raise ValueError(
            "Neuronale Demo unterstützt Fach 0..5 und ganze Eingaben 0..9."
        )
    x = np.zeros(8, dtype=np.float64)
    x[:2] = [a / 9, b / 9]
    x[2 + domain] = 1
    return x


def task_split(domain, a, b):
    # Gleiche Operandenpaare bleiben in allen verwandten Fächern im selben Split.
    # Sonst wäre z.B. Mathe-Prüfung (2,3) bereits Physik-Trainingsmaterial.
    key = f"ugin-task-v{TASK_VERSION}:{a}:{b}"
    bucket = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 10
    return "train" if bucket < 6 else ("validation" if bucket < 8 else "sealed")


def dataset(split, domains=None):
    rows = [
        (d, a, b)
        for d in (range(6) if domains is None else domains)
        for a in range(10)
        for b in range(10)
        if task_split(d, a, b) == split
    ]
    return (
        np.array([features(*row) for row in rows]),
        np.array([task_label(*row) for row in rows], dtype=np.int64),
        rows,
    )


class Brain:
    def __init__(self, seed=27):
        rng = np.random.default_rng(seed)
        self.weights = {}
        for i, (fan_in, fan_out) in enumerate(zip(ARCH[:-1], ARCH[1:])):
            self.weights[f"w{i}"] = rng.normal(
                0, np.sqrt(2 / (fan_in + fan_out)), (fan_in, fan_out)
            )
            self.weights[f"b{i}"] = np.zeros(fan_out)
        self.steps = 0

    def clone(self):
        return copy.deepcopy(self)

    def forward(self, x):
        h1 = np.tanh(x @ self.weights["w0"] + self.weights["b0"])
        h2 = np.tanh(h1 @ self.weights["w1"] + self.weights["b1"])
        logits = h2 @ self.weights["w2"] + self.weights["b2"]
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        return h1, h2, probs

    def predict(self, domain, a, b):
        probs = self.forward(features(domain, a, b)[None])[2][0]
        return {
            "answer": int(probs.argmax()),
            "softmax": float(probs.max()),
            "warning": "Softmax ist keine kalibrierte Wahrscheinlichkeit für Richtigkeit.",
        }

    def train(
        self,
        epochs=80,
        seed=1,
        should_stop=lambda: False,
        progress=lambda *_: None,
        domains=None,
    ):
        x, y, _ = dataset("train", domains)
        rng = np.random.default_rng(seed)
        # Adam-Zustand gilt für dieses Kandidatenexperiment. Nach Neustart startet
        # ein neuer Kandidat von den letzten validen Gewichten, kein falsches Resume.
        m = {k: np.zeros_like(v) for k, v in self.weights.items()}
        v = {k: np.zeros_like(val) for k, val in self.weights.items()}
        t, loss = 0, 0.0
        for epoch in range(epochs):
            if should_stop():
                return {"interrupted": True, "loss": loss, "epochs": epoch}
            order = rng.permutation(len(x))
            for start in range(0, len(x), 48):
                if should_stop():
                    return {"interrupted": True, "loss": loss, "epochs": epoch}
                ix = order[start : start + 48]
                bx, by = x[ix], y[ix]
                h1, h2, p = self.forward(bx)
                loss = float(-np.log(p[np.arange(len(by)), by] + 1e-12).mean())
                delta = p.copy()
                delta[np.arange(len(by)), by] -= 1
                delta /= len(by)
                grads = {"w2": h2.T @ delta, "b2": delta.sum(axis=0)}
                d2 = (delta @ self.weights["w2"].T) * (1 - h2**2)
                grads.update(w1=h1.T @ d2, b1=d2.sum(axis=0))
                d1 = (d2 @ self.weights["w1"].T) * (1 - h1**2)
                grads.update(w0=bx.T @ d1, b0=d1.sum(axis=0))
                t += 1
                for k, g in grads.items():
                    g = np.clip(g, -1, 1)
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g**2
                    self.weights[k] -= (
                        0.003
                        * (m[k] / (1 - 0.9**t))
                        / (np.sqrt(v[k] / (1 - 0.999**t)) + 1e-8)
                    )
                self.steps += 1
            if epoch % 10 == 0:
                progress(epoch, loss)
        return {"interrupted": False, "loss": loss, "epochs": epochs}

    def evaluate(self, split="validation"):
        if split not in ("train", "validation", "sealed"):
            raise ValueError("Unbekannter Datensplit")
        x, y, rows = dataset(split)
        prediction = self.forward(x)[2].argmax(axis=1)
        correct = prediction == y
        per_domain = {}
        for d, name in enumerate(DOMAINS):
            indices = np.array([r[0] == d for r in rows])
            per_domain[name] = float(correct[indices].mean())
        return {
            "split": split,
            "accuracy": float(correct.mean()),
            "count": len(y),
            "domains": per_domain,
            "task_version": TASK_VERSION,
            "scope": "Sechs kleine synthetische Aufgabenfamilien, kein Nachweis allgemeiner Intelligenz.",
        }

    def encode(self):
        stream = io.BytesIO()
        np.savez_compressed(
            stream, **self.weights, steps=np.array([self.steps], dtype=np.int64)
        )
        return stream.getvalue()

    @classmethod
    def decode(cls, payload):
        if len(payload) > 2_000_000:
            raise Denied("Modell zu groß.")
        brain = cls()
        try:
            with zipfile.ZipFile(io.BytesIO(payload)) as container:
                if len(container.infolist()) != 7 or any(
                    info.file_size > 100000 for info in container.infolist()
                ):
                    raise ValueError("Unzulässige entpackte Modellgröße")
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                if set(archive.files) != set(brain.weights) | {"steps"}:
                    raise ValueError("Falsches Modellschema")
                for key, expected in brain.weights.items():
                    value = archive[key]
                    if (
                        value.shape != expected.shape
                        or value.dtype != np.float64
                        or not np.isfinite(value).all()
                    ):
                        raise ValueError("Ungültige Gewichte")
                    brain.weights[key] = value.copy()
                steps = archive["steps"]
                if (
                    steps.dtype != np.int64
                    or steps.shape != (1,)
                    or not 0 <= steps[0] <= 10**12
                ):
                    raise ValueError("Ungültiger Trainingszähler")
                brain.steps = int(steps[0])
        except Exception as exc:
            raise Denied("Checkpoint kann nicht sicher geladen werden.") from exc
        return brain


class Checkpoints:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, brain, metrics):
        payload = brain.encode()
        sha = hashlib.sha256(payload).hexdigest()
        name = sha + ".npz"
        atomic_write(self.root / name, payload)
        previous = (
            read_json(self.root / "current.json")
            if (self.root / "current.json").exists()
            else None
        )
        pointer = {
            "schema": 1,
            "file": name,
            "sha256": sha,
            "steps": brain.steps,
            "metrics": metrics,
        }
        if previous:
            atomic_write(self.root / "previous.json", canonical(previous))
        atomic_write(self.root / "current.json", canonical(pointer))
        # Begrenzte Aufbewahrung: aktueller + vorheriger Stand, weitere Backups separat.
        keep = {name, previous["file"] if previous else name}
        for old in self.root.glob("*.npz"):
            if old.name not in keep:
                old.unlink()
        return pointer

    def _load(self, pointer):
        if pointer.get("schema") != 1:
            raise Denied("Unbekanntes Checkpointschema.")
        expected = pointer["sha256"]
        if (
            len(expected) != 64
            or any(c not in "0123456789abcdef" for c in expected)
            or pointer["file"] != expected + ".npz"
        ):
            raise Denied("Ungültiger Checkpointpfad.")
        path = self.root / pointer["file"]
        if path.is_symlink() or path.stat().st_size > 2_000_000:
            raise Denied("Unzulässiger Checkpointpfad oder Dateigröße.")
        with path.open("rb") as source:
            payload = source.read(2_000_001)
        if len(payload) > 2_000_000:
            raise Denied("Checkpoint überschreitet Größenlimit.")
        if hashlib.sha256(payload).hexdigest() != expected:
            raise Denied("Manipulierter oder beschädigter Checkpoint.")
        return Brain.decode(payload)

    def load(self):
        path = self.root / "current.json"
        if not path.exists():
            if list(self.root.glob("*.npz")) or (self.root / "previous.json").exists():
                raise Denied(
                    "Checkpointzeiger fehlt; explizite Wiederherstellung nötig."
                )
            return Brain(), "zufällige Anfangsgewichte"
        try:
            return self._load(read_json(path)), "aktueller geprüfter Stand"
        except (OSError, ValueError, KeyError, Denied):
            try:
                return self._load(
                    read_json(self.root / "previous.json")
                ), "Rollback auf vorherigen Stand; Integritätsprüfung erforderlich"
            except (OSError, ValueError, KeyError, Denied) as exc:
                raise Denied("Kein gültiger Checkpoint; Training gesperrt.") from exc


def promotion_allowed(baseline, candidate):
    improvement = candidate["accuracy"] >= baseline["accuracy"] + 0.005
    no_forgetting = all(
        candidate["domains"][d] >= value - 0.03
        for d, value in baseline["domains"].items()
    )
    return improvement and no_forgetting


def transfer_experiment(brain, epochs=20):
    before = brain.evaluate()
    experiment = brain.clone()
    experiment.train(epochs, seed=431, domains=[0])
    after = experiment.evaluate()
    return {
        "method": "Nur Mathematik trainiert, Physik/Programmierung separat geprüft; nicht produktiv übernommen.",
        "physics_delta": after["domains"]["Physik"] - before["domains"]["Physik"],
        "programming_delta": after["domains"]["Programmierung"]
        - before["domains"]["Programmierung"],
    }

"""Persistent owner notes with learned latent semantic retrieval; no authority."""

import re
import time
from collections import Counter

import numpy as np


def terms(text):
    return re.findall(r"[\w]{2,}", text.casefold())


class SemanticMemory:
    def __init__(self, store, manager=None):
        self.store = store
        store.execute(
            "CREATE TABLE IF NOT EXISTS semantic_notes(id INTEGER PRIMARY KEY, text TEXT NOT NULL, source TEXT NOT NULL, at REAL NOT NULL, active INTEGER NOT NULL)"
        )
        self.signature = None
        self.manager = None
        if manager is not None:
            self.attach(manager)

    def attach(self, manager, name="semantic-index"):
        """Let a ComponentManager drop the derived index; notes stay in SQLite."""
        manager.register(name, lambda: self, unloader=lambda m: m.unload_index())
        self.manager, self.component = manager, name

    def memory_parts(self):
        return [getattr(self, k, None) for k in ("idf", "axes", "vectors")]

    def unload_index(self):
        # Derived data only; rebuilt from the persistent notes on next search.
        for key in ("vocab", "idf", "axes", "vectors"):
            self.__dict__.pop(key, None)
        self.signature = None

    def add(self, text, source="owner assertion"):
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 4000:
            raise ValueError("Memory needs 1–4000 characters")
        if not isinstance(source, str) or not 1 <= len(source) <= 500:
            raise ValueError("Memory provenance required")
        return self.store.execute(
            "INSERT INTO semantic_notes(text,source,at,active) VALUES(?,?,?,1)",
            (text.strip(), source, time.time()),
        ).lastrowid

    def forget(self, identifier):
        # Delete the content itself, not merely hide it from retrieval.
        self.store.execute("DELETE FROM semantic_notes WHERE id=?", (int(identifier),))
        self.signature = None

    def search(self, query, limit=3):
        if self.manager is None:
            return self._search(query, limit)
        with self.manager.use(self.component):
            return self._search(query, limit)

    def _search(self, query, limit):
        if (
            not isinstance(query, str)
            or not 1 <= len(query) <= 4000
            or not 1 <= limit <= 10
        ):
            raise ValueError("Invalid memory query")
        rows = self.store.execute(
            "SELECT id,text,source FROM semantic_notes WHERE active=1 ORDER BY id DESC LIMIT 5000"
        ).fetchall()
        if not rows:
            return []
        signature = tuple(rows)
        if signature != self.signature:
            counts = [Counter(terms(row[1])) for row in rows]
            df = Counter(t for c in counts for t in c)
            vocabulary = [t for t, _ in df.most_common(256)]
            self.vocab = {t: i for i, t in enumerate(vocabulary)}
            self.idf = np.array(
                [np.log((1 + len(rows)) / (1 + df[t])) + 1 for t in vocabulary]
            )
            matrix = np.zeros((len(rows), len(vocabulary)), dtype=np.float64)
            for i, count in enumerate(counts):
                for term, amount in count.items():
                    if term in self.vocab:
                        matrix[i, self.vocab[term]] = 1 + np.log(amount)
            matrix *= self.idf
            if vocabulary:
                _, _, axes = np.linalg.svd(matrix, full_matrices=False)
                self.axes = axes[: min(32, len(axes))]
                self.vectors = matrix @ self.axes.T
                self.vectors /= np.maximum(
                    np.linalg.norm(self.vectors, axis=1, keepdims=True), 1e-12
                )
            else:
                self.axes = np.zeros((0, 0))
                self.vectors = np.zeros((len(rows), 0))
            self.signature = signature
        tokens = Counter(terms(query))
        vector = np.zeros(len(self.vocab))
        for t, n in tokens.items():
            if t in self.vocab:
                vector[self.vocab[t]] = 1 + np.log(n)
        vector = (vector * self.idf) @ self.axes.T
        vector /= max(np.linalg.norm(vector), 1e-12)
        latent = self.vectors @ vector
        results = []
        for i, (identifier, text, source) in enumerate(rows):
            words = set(terms(text))
            lexical = len(set(tokens) & words) / max(1, len(set(tokens) | words))
            score = 0.7 * float(latent[i]) + 0.3 * lexical
            if score > 0.05:
                results.append(
                    dict(
                        id=identifier,
                        text=text,
                        source=source,
                        score=score,
                        status="unverified owner note",
                    )
                )
        return sorted(results, key=lambda r: (-r["score"], -r["id"]))[:limit]

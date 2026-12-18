"""Fachübergreifender Abruf aus aktiven Trainingsbeispielen mit eigenen Gewichten.

Keine Lehrdatenfreigabe, kein Wahrheitsurteil. Latente Ähnlichkeit ist nicht als
kalibrierte Sicherheit interpretierbar; lexicaler Vorfilter ist explizit.
"""

import hashlib
import re

import numpy as np

from .common import Denied


def words(text):
    return set(re.findall(r"\w+", text.casefold()))


class MemoryRouter:
    def __init__(self):
        self.signature = None
        self.vectors = {}

    def retrieve(self, model, query, count=3, stop=lambda: False):
        if (
            not isinstance(query, str)
            or not 1 <= len(query.strip()) <= 2000
            or type(count) is not int
            or not 1 <= count <= 5
        ):
            raise Denied(
                "Gedächtnisabruf benötigt 1–2000 Zeichen und höchstens fünf Treffer."
            )
        signature = (
            hashlib.sha256(model.encode()).hexdigest(),
            model.corpus.split_digest("train"),
        )
        if signature != self.signature:
            self.signature = signature
            self.vectors = {}
        terms = words(query)
        # Alle Fächer dürfen beitragen. Nur aktive Trainingsreferenzen, nie Sealed.
        examples = sorted(
            model.corpus.select("train"),
            key=lambda e: (-len(terms & words(e.question)), e.id),
        )[:32]
        query_vector = model.representation(query)
        result = []
        for example in examples:
            if stop():
                break
            if example.id not in self.vectors:
                if len(self.vectors) >= 128:
                    self.vectors.clear()
                self.vectors[example.id] = model.representation(
                    example.question, example.domain
                )
            latent = float(np.dot(query_vector, self.vectors[example.id]))
            lexical = len(terms & words(example.question)) / max(
                1, len(terms | words(example.question))
            )
            result.append(
                {
                    "id": example.id,
                    "domain": example.domain,
                    "question": example.question[:240],
                    "answer": example.answer[:1200],
                    "provenance": example.provenance[:240],
                    "family": example.family,
                    "split": example.split,
                    "score": 0.7 * latent + 0.3 * lexical,
                }
            )
        return sorted(result, key=lambda item: item["score"], reverse=True)[:count]

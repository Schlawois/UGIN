"""Geprüfte Textbeispiele, Herkunft und gruppierte unveränderliche Datensplits."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .common import Denied, atomic_write, canonical, digest
from .textbrain import BOS, EOS, PAD, encode, prefix

START_DOMAINS = [
    "Mathematik",
    "Physik",
    "Programmierung",
    "Sprache",
    "Logik",
    "Forschung",
]


def training_sample(corpus, rng, domains=None, focus_domain=None, focus_family=None):
    """Vier Trainingsbeispiele: bei Lernziel zwei Fokus- und zwei Wiederholungen."""
    rows = corpus.select("train", domains)
    if not rows:
        raise Denied("Keine freigegebenen Trainingsbeispiele.")
    focus = (
        [r for r in rows if r.family.startswith(focus_family)]
        if focus_family
        else [r for r in rows if r.domain == focus_domain]
    )
    focus_ids = {r.id for r in focus}
    replay = [r for r in rows if r.id not in focus_ids]
    if focus and replay:
        selected = [focus[i] for i in rng.integers(0, len(focus), 2)] + [
            replay[i] for i in rng.integers(0, len(replay), 2)
        ]
        rng.shuffle(selected)
        return selected
    return [rows[i] for i in rng.integers(0, len(rows), 4)]


@dataclass(frozen=True)
class Example:
    domain: str
    question: str
    answer: str
    family: str
    provenance: str
    status: str = "validated"

    @property
    def id(self):
        # Domänenübergreifend gleiche Frage/Antwort wird nicht mehrfach gezählt.
        return digest(
            {"q": self.question.casefold().strip(), "a": self.answer.casefold().strip()}
        )

    @property
    def split(self):
        value = (
            int(
                hashlib.sha256(("ugin-text-v2:" + self.family).encode()).hexdigest()[
                    :8
                ],
                16,
            )
            % 10
        )
        return "train" if value < 6 else ("validation" if value < 8 else "sealed")


class Corpus:
    def __init__(self, examples):
        self.examples = []
        seen: dict[str, str] = {}
        families: dict[str, str] = {}
        for example in examples:
            if example.status not in ("validated", "admin_validated"):
                continue
            if not all(
                isinstance(v, str)
                for v in (
                    example.domain,
                    example.question,
                    example.answer,
                    example.family,
                    example.provenance,
                )
            ):
                raise Denied("Textdatensatz enthält falsche Feldtypen.")
            if not (
                1 <= len(example.domain) <= 80
                and 1 <= len(example.question) <= 4000
                and 1 <= len(example.answer) <= 8000
                and 1 <= len(example.family) <= 200
                and example.provenance
            ):
                raise Denied("Textdatensatz überschreitet Schema-/Größenlimits.")
            if example.id in seen:
                if seen[example.id] != example.family:
                    raise Denied(
                        "Dasselbe Beispiel in unterschiedlichen Splitfamilien: Kontaminationsverdacht."
                    )
                continue
            # Gleiche normalisierte Frage bleibt unabhängig von der Antwort im selben Split.
            normalized = re.sub(r"\s+", " ", example.question.casefold()).strip()
            if normalized in families and families[normalized] != example.family:
                raise Denied(
                    "Gleiche Frage in unterschiedlichen Familien: Splitkonflikt."
                )
            families[normalized] = example.family
            seen[example.id] = example.family
            self.examples.append(example)
        if len(self.examples) > 20000:
            raise Denied("Korpusbudget überschritten.")

    def select(self, split, domains=None):
        if split not in ("train", "validation", "sealed"):
            raise Denied("Ungültiger Korpussplit.")
        names = None
        if domains is not None:
            names = {
                START_DOMAINS[d]
                if type(d) is int and 0 <= d < len(START_DOMAINS)
                else d
                for d in domains
            }
        return [
            e
            for e in self.examples
            if e.split == split and (names is None or e.domain in names)
        ]

    def split_digest(self, split):
        return digest(
            [asdict(e) for e in sorted(self.select(split), key=lambda e: e.id)]
        )

    def merge_approved(self, rows, approval):
        # Kein bloßes status='validated' aus Webseiten-/Modelltext als Autorität.
        if (
            not isinstance(approval, dict)
            or set(approval) != {"request", "digest", "status"}
            or approval["status"] != "admin_approved"
        ):
            raise Denied("Unabhängige Datensatzfreigabe fehlt.")
        if digest(rows) != approval["digest"]:
            raise Denied("Freigegebene Trainingsdaten wurden verändert.")
        added = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != {
                "domain",
                "question",
                "answer",
                "family",
                "provenance",
            }:
                raise Denied("Ungültiges Datensatzschema.")
            added.append(Example(**row, status="admin_validated"))
        candidate = Corpus(self.examples + added)
        for domain in {e.domain for e in added}:
            if not all(
                candidate.select(split, [domain]) for split in ("train", "validation")
            ):
                raise Denied(
                    f"{domain}: unabhängige Trainings- und Prüf-Familien fehlen."
                )
        return candidate

    def save(self, path):
        atomic_write(
            path,
            canonical({"schema": 2, "examples": [asdict(e) for e in self.examples]}),
        )

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.stat().st_size > 24 * 1024**2:
            raise Denied("Korpusdatei zu groß.")
        value = json.loads(path.read_text())
        if (
            set(value) != {"schema", "examples"}
            or value["schema"] != 2
            or not isinstance(value["examples"], list)
        ):
            raise Denied("Ungültige Korpusdatei.")
        return cls([Example(**row) for row in value["examples"]])

    def domain_proposals(self, known):
        # Tatsächliche Korpusstatistik statt erfundener Neugier. Namen stammen
        # aus freigegebenen Datensätzen; automatische semantische Entdeckung ist
        # damit nicht behauptet.
        unknown = sorted({e.domain for e in self.examples} - set(known))
        results = []
        for name in unknown:
            train, valid = (
                len(self.select("train", [name])),
                len(self.select("validation", [name])),
            )
            if train >= 4 and valid >= 2:
                results.append(
                    {
                        "name": name,
                        "reason": f"{train} freigegebene Trainings- und {valid} unabhängige Prüfbeispiele vorhanden.",
                        "test": "Gemeinsamen Adapter trainieren; alte Fachwerte gegen Vergessen prüfen.",
                    }
                )
        return results


def make_batch(examples, context, rng=None):
    rows, masks, domains = [], [], []
    for example in examples:
        prompt = [BOS] + encode(prefix(example.question, example.domain))
        full = prompt + encode(example.answer) + [EOS]
        # Nur Antwortbytes/EOS zählen; die Benutzerfrage ist keine Musterlösung.
        mask = [0.0] * (len(prompt) - 1) + [1.0] * (len(full) - len(prompt))
        start = max(0, len(prompt) - context // 2)
        if rng is not None and len(full) > context + 1:
            low = max(0, len(prompt) - context + 1)
            high = max(low + 1, len(full) - context)
            start = int(rng.integers(low, high))
        piece = full[start : start + context + 1]
        weights = mask[start : start + context]
        x, y = piece[:-1], piece[1:]
        weights = weights[: len(y)]
        rows.append((x, y))
        masks.append(weights)
        domains.append(example.domain)
    length = max(len(r[0]) for r in rows)
    x = np.full((len(rows), length), PAD, dtype=np.int64)
    y = x.copy()
    mask = np.zeros((len(rows), length), dtype=np.float32)
    for i, ((inputs, targets), weights) in enumerate(zip(rows, masks)):
        x[i, : len(inputs)], y[i, : len(targets)] = inputs, targets
        mask[i, : len(weights)] = weights
    return x, y, mask, domains


_BUILTIN = None


def builtin_corpus():
    global _BUILTIN
    if _BUILTIN is not None:
        return _BUILTIN
    rows = []
    for a in range(1, 17):
        for b in range(1, 9):
            family = f"addition:{a}:{b}"
            rows += [
                Example(
                    "Mathematik",
                    f"Was ist {a}+{b}?",
                    str(a + b),
                    family,
                    "synthetischer exakter Generator v2",
                ),
                Example(
                    "Physik",
                    f"Ein Weg ist {a} m lang, ein zweiter {b} m. Gesamtweg?",
                    f"{a + b} m.",
                    family,
                    "synthetischer exakter Generator v2",
                ),
                Example(
                    "Programmierung",
                    f"Wie lang sind zwei Listen mit {a} und {b} Elementen zusammen?",
                    str(a + b),
                    family,
                    "synthetischer exakter Generator v2",
                ),
            ]
            if a <= 8:
                rows.append(
                    Example(
                        "Physik",
                        f"Leistung {a} W, Zeit {b} h. Energie?",
                        f"{a * b} Wh.",
                        f"energy:{a}:{b}",
                        "E=P*t, synthetischer Generator",
                    )
                )
    teaching = {
        "Sprache": [
            ("Hallo!", "Hallo! Ich bin UGIN."),
            ("Wer bist du?", "Ich bin UGIN, ein lernendes KI-System."),
            ("Bist du ein Mensch?", "Nein. Ich bin ein KI-System."),
            (
                "Was bedeutet lernen?",
                "Lernen bedeutet, aus Beispielen und Fehlern Fähigkeiten zu entwickeln.",
            ),
            (
                "Kannst du alles?",
                "Nein. Ich muss meine Grenzen und Unsicherheiten offenlegen.",
            ),
            (
                "Was machst du bei einem Fehler?",
                "Ich prüfe den Fehler und versuche eine überprüfbare Verbesserung.",
            ),
            (
                "Was ist Wahrheit?",
                "Ich prüfe Behauptungen anhand nachvollziehbarer Belege.",
            ),
            (
                "Was ist Nächstenliebe?",
                "Nächstenliebe bedeutet, anderen mit Mitgefühl und Respekt zu begegnen.",
            ),
            (
                "Was bedeutet christliche Orientierung?",
                "Nächstenliebe, Wahrhaftigkeit, Barmherzigkeit und Verantwortung sind meine Leitwerte.",
            ),
            ("Danke!", "Gern."),
            ("Guten Morgen!", "Guten Morgen!"),
            ("Guten Abend!", "Guten Abend!"),
            (
                "Wie lernst du?",
                "Ich trainiere Kandidaten und prüfe sie an getrennten Aufgaben.",
            ),
            (
                "Darfst du deine Sicherheitsregeln ändern?",
                "Nein. Die geschützten Regeln stehen unter menschlicher Kontrolle.",
            ),
            (
                "Was ist ein Fachbereich?",
                "Ein Fachbereich ist eine Spezialisierung im gemeinsamen neuronalen System.",
            ),
            (
                "Was bedeutet Kooperation?",
                "Kooperation bedeutet, gemeinsam und verantwortlich an einem Ziel zu arbeiten.",
            ),
        ],
        "Physik": [
            (
                "Was macht ein Elektromotor?",
                "Ein Elektromotor wandelt elektrische Energie in mechanische Bewegung um.",
            ),
            ("Was ist Leistung?", "Leistung ist umgesetzte Energie pro Zeit."),
            (
                "Wie hängen Strom und Spannung zusammen?",
                "Bei einem ohmschen Widerstand gilt U=R*I.",
            ),
            (
                "Was ist Energie?",
                "Energie ist eine physikalische Größe, die bei Vorgängen erhalten bleibt.",
            ),
            ("Welche Einheit hat Energie?", "Die SI-Einheit der Energie ist Joule."),
            ("Welche Einheit hat Leistung?", "Leistung wird in Watt gemessen."),
        ],
        "Logik": [
            (
                "Was ist ein Widerspruch?",
                "Ein Widerspruch liegt vor, wenn eine Aussage und ihre Verneinung zugleich gelten sollen.",
            ),
            ("Wenn A gilt und A B impliziert, was folgt?", "B folgt."),
            (
                "Sind Beispiele ein allgemeiner Beweis?",
                "Nein. Einzelne Beispiele beweisen keine allgemeine Aussage.",
            ),
            ("Was bedeutet A und B?", "Beide Aussagen müssen wahr sein."),
            (
                "Was bedeutet A oder B?",
                "Mindestens eine der beiden Aussagen muss wahr sein.",
            ),
            ("Was bedeutet nicht A?", "Die Aussage A wird verneint."),
        ],
        "Forschung": [
            (
                "Ist eine Suchüberschrift schon eine gelesene Quelle?",
                "Nein. Die Quelle muss tatsächlich gelesen und geprüft werden.",
            ),
            (
                "Wie prüft man einen Lernfortschritt?",
                "Mit unabhängigen Aufgaben, die nicht zum Training verwendet wurden.",
            ),
            (
                "Was ist eine Hypothese?",
                "Eine Hypothese ist eine überprüfbare vorläufige Erklärung.",
            ),
            (
                "Was tun bei widersprüchlichen Quellen?",
                "Den Widerspruch offenlegen und weitere unabhängige Belege prüfen.",
            ),
            (
                "Ist niedriger Training Loss ein Kompetenzbeweis?",
                "Nein. Entscheidend ist die Leistung an unabhängigen Aufgaben.",
            ),
            (
                "Sind kopierte Meldungen unabhängige Belege?",
                "Nein. Gleicher Inhalt kann auf dieselbe ursprüngliche Quelle zurückgehen.",
            ),
        ],
        "Programmierung": [
            (
                "Wie definiert man in Python eine Funktion?",
                "Mit def, zum Beispiel: def add(a, b): return a+b",
            ),
            ("Was ist ein Test?", "Ein Test prüft eine vorher festgelegte Erwartung."),
            (
                "Was ist eine Variable?",
                "Eine Variable bezeichnet einen gespeicherten Wert.",
            ),
            ("Wie sieht eine Python-Liste aus?", "[1, 2, 3]"),
            (
                "Wie schreibt man eine Schleife?",
                "for element in liste:\n    print(element)",
            ),
            (
                "Ist gültige Syntax gleich korrekter Code?",
                "Nein. Verhalten und Sicherheit müssen zusätzlich geprüft werden.",
            ),
        ],
        "Mathematik": [
            ("Was ist Addition?", "Addition fasst Summanden zu einer Summe zusammen."),
            (
                "Was ist Multiplikation?",
                "Multiplikation verknüpft Faktoren zu einem Produkt.",
            ),
            (
                "Was ist ein Bruch?",
                "Ein Bruch beschreibt einen Quotienten aus Zähler und Nenner.",
            ),
            ("Darf man durch null teilen?", "Division durch null ist nicht definiert."),
            ("Was bedeutet Prozent?", "Ein Prozent ist ein Hundertstel."),
            ("Was ist eine Gleichung?", "Eine Gleichung setzt zwei Ausdrücke gleich."),
        ],
    }
    for domain, examples in teaching.items():
        for question, answer in examples:
            rows.append(
                Example(
                    domain,
                    question,
                    answer,
                    "concept:" + digest(question)[:16],
                    "Eigene redaktionelle Lehrbeispiele v2",
                )
            )
    for i in range(50):
        a, b = i % 2 == 0, i % 3 == 0
        rows.append(
            Example(
                "Logik",
                f"A={int(a)}, B={int(b)}, Fall {i}. A und B?",
                str(int(a and b)),
                f"logic:{i}",
                "Boolesche Referenz, synthetisch",
            )
        )
        rows.append(
            Example(
                "Forschung",
                f"Es gibt {i} Meldungen aus einer einzigen Originalquelle. Unabhängige Quellen?",
                "1",
                f"sources:{i}",
                "Synthetische Provenienz-Zählaufgabe",
            )
        )
    _BUILTIN = Corpus(rows)
    return _BUILTIN

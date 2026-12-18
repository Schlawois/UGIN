"""Wachsende, exakt geprüfte Aufgaben statt endloser Wiederholung derselben Datei."""

from .common import Denied
from .corpus import Corpus, Example, builtin_corpus


def curriculum(level):
    if type(level) is not int or not 0 <= level <= 8:
        raise Denied("Curriculumbudget: Stufen 0 bis 8.")
    rows = list(builtin_corpus().examples)
    for stage in range(1, level + 1):
        lower, upper = 16 * 2 ** (stage - 1), 16 * 2**stage
        for i in range(48):
            a = lower + (i * 17) % (upper - lower)
            b = 1 + (i * 7 + stage) % max(2, upper // 2)
            provenance = f"Exakter Curriculums-Generator v2, Stufe {stage}"
            family = f"addition:{a}:{b}"
            rows.extend(
                [
                    Example(
                        "Mathematik",
                        f"Was ist {a}+{b}?",
                        str(a + b),
                        family,
                        provenance,
                    ),
                    Example(
                        "Physik",
                        f"Ein Weg ist {a} m lang, ein zweiter {b} m. Gesamtweg?",
                        f"{a + b} m.",
                        family,
                        provenance,
                    ),
                    Example(
                        "Programmierung",
                        f"Wie lang sind zwei Listen mit {a} und {b} Elementen zusammen?",
                        str(a + b),
                        family,
                        provenance,
                    ),
                ]
            )
        for i in range(24):
            a, b = stage * 17 + i, i % 7 + 1
            rows.append(
                Example(
                    "Mathematik",
                    f"Löse x+{a}={a + b}.",
                    f"x={b}",
                    f"linear:{a}:{b}",
                    f"Exakt geprüfte lineare Gleichung, Stufe {stage}",
                )
            )
    return Corpus(rows)

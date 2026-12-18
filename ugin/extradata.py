"""Exact synthetic practice for prerequisite subjects that studydata lacks.

Rows use the modeldata 6-key schema. Values come from a SHA-256 counter, so
families and answers are identical on every machine and Python version.
studydata.rows stays untouched (its output is pinned elsewhere).
"""

import hashlib
import json
import re
from collections import Counter
from fractions import Fraction

LICENSE = "UGIN project-owned synthetic curriculum"
LEVELS = range(0, 9)
PER_STAGE = 100  # hundreds of exact rows per stage, enough to show the rule


def _ints(seed, count, low, high):
    return [
        low
        + int.from_bytes(hashlib.sha256(f"{seed}:{i}".encode()).digest()[:4], "big")
        % (high - low + 1)
        for i in range(count)
    ]


def _compact(values):
    return json.dumps(values, separators=(",", ":"))


def _statistik(stage):
    high, size = 9 + 5 * stage, 3 + min(stage, 4)
    for index in range(PER_STAGE):
        values = _ints(f"mean:{stage}:{index}", size, 0, high)
        yield (
            f"Berechne den Mittelwert von {json.dumps(values)}. Antworte als ganze Zahl oder gekürzter Bruch.",
            Fraction(sum(values), len(values)),
            "statistik-mean:" + _compact(values),
        )
        values = _ints(f"median:{stage}:{index}", size + index % 2, 0, high)
        ordered, middle = sorted(values), len(values) // 2
        median = (
            Fraction(ordered[middle])
            if len(values) % 2
            else Fraction(ordered[middle - 1] + ordered[middle], 2)
        )
        yield (
            f"Bestimme den Median von {json.dumps(values)}. Antworte als ganze Zahl oder gekürzter Bruch.",
            median,
            "statistik-median:" + _compact(values),
        )
        values = _ints(f"range:{stage}:{index}", size, 0, high)
        yield (
            f"Bestimme die Spannweite (Maximum minus Minimum) von {json.dumps(values)}.",
            max(values) - min(values),
            "statistik-range:" + _compact(values),
        )
        values = _ints(f"mode:{stage}:{index}", size, 0, high)
        values.append(values[index % size])
        top = Counter(values).most_common()
        if len(top) == 1 or top[0][1] > top[1][1]:
            yield (
                f"Welcher Wert kommt in {json.dumps(values)} am häufigsten vor?",
                top[0][0],
                "statistik-mode:" + _compact(values),
            )


def _wahrscheinlichkeit(stage):
    suffix = " Gekürzter Bruch."
    if stage == 0:
        for total in range(2, 13):
            ways = sum(1 for a in range(1, 7) for b in range(1, 7) if a + b == total)
            yield (
                f"Zwei faire Würfel: Wahrscheinlichkeit für die Augensumme {total}?"
                + suffix,
                Fraction(ways, 36),
                f"wahrscheinlichkeit-augensumme:{total}",
            )
    flips = 2 + min(stage, 4)
    for heads in range(flips + 1):
        ways = Fraction(
            len([m for m in range(1 << flips) if bin(m).count("1") == heads]),
            1 << flips,
        )
        yield (
            f"{flips} faire Münzwürfe: Wahrscheinlichkeit für genau {heads}-mal Kopf?"
            + suffix,
            ways,
            f"wahrscheinlichkeit-muenzen:{flips}:{heads}",
        )
    for index in range(PER_STAGE):
        red, blue = _ints(f"urn:{stage}:{index}", 2, 1, 3 + 2 * stage)
        yield (
            f"Urne mit {red} roten und {blue} blauen Kugeln, ein Zug: Wahrscheinlichkeit für rot?"
            + suffix,
            Fraction(red, red + blue),
            f"wahrscheinlichkeit-urne:{red}:{blue}",
        )
        mask = 1 + _ints(f"die:{stage}:{index}", 1, 0, 61)[0]  # 1..62: proper subset
        faces = [f for f in range(1, 7) if mask >> (f - 1) & 1]
        yield (
            "Fairer Würfel, ein Wurf: Wahrscheinlichkeit für eine Augenzahl aus {"
            + ", ".join(map(str, faces))
            + "}?"
            + suffix,
            Fraction(len(faces), 6),
            "wahrscheinlichkeit-wuerfel:" + "".join(map(str, faces)),
        )


GENERATORS = {"Statistik": _statistik, "Wahrscheinlichkeit": _wahrscheinlichkeit}


def available(domain):
    return domain in GENERATORS


def rows(domain, level):
    """All stages 0..level (rows(d, 0) is a subset of rows(d, 8)); exact answers."""
    if not available(domain):
        raise ValueError("Kein exakter Generator für " + str(domain))
    if type(level) is not int or level not in LEVELS:
        raise ValueError("Stufe muss 0 bis 8 sein")
    result, questions = {}, set()
    for stage in range(level + 1):
        provenance = (
            f"UGIN exakte synthetische Übung {domain}, Stufe {stage}; "
            "Referenz exakt berechnet"
        )
        for question, answer, family in GENERATORS[domain](stage):
            if family in result:
                continue
            question = "[" + domain + "] " + question
            normalized = re.sub(r"\s+", " ", question.casefold()).strip()
            if normalized in questions:
                raise ValueError("Doppelte generierte Frage " + family)
            questions.add(normalized)
            result[family] = {
                "domain": domain,
                "question": question,
                "answer": str(answer),
                "family": family,
                "provenance": provenance,
                "license": LICENSE,
            }
    return list(result.values())

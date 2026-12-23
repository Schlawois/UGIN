"""Exact bounded curriculum extensions; families stay fixed across subjects.

Every level holds thousands of systematic rows. Finite tables (single-digit
sums, the 1..10 times table, Boolean operators, alphabet, plurals) and the
concept texts are taught completely (modeldata.RECALL_TYPES); every held-out
family is computable from its question by a rule shown in train, so a perfect
learner can pass every review. Values are pure functions of the level.
"""

import functools
import hashlib
import itertools
import json
import random
import re

from .curriculum import curriculum
from .modeldata import ROUTE_PREFIX, ROUTING, ROUTING_QUESTION, family_type, prompt
from .verbund import PLANNING, chain, chains, fits, planning_rows


def pair_family(kind, a, b):
    """Commutative facts: a+b and b+a (a*b and b*a) share one family, so a
    held-out pair is never taught in swapped order."""
    return f"{kind}:{min(a, b)}:{max(a, b)}"


def sum_family(a, b):
    # The single-digit table is taught completely (modeldata.RECALL_TYPES).
    return pair_family("add-table" if max(a, b) <= 9 else "addition", a, b)


def product_family(a, b):
    return pair_family("mul-table" if max(a, b) <= 10 else "mul", a, b)


def source_lists(seed, count):
    """Deterministic report lists by original source (answers 1..5 vary)."""
    found: list[str] = []
    i = 0
    while len(found) < count:
        h = hashlib.sha256(f"{seed}:{i}".encode()).digest()
        size, pool = 2 + h[0] % 5, 1 + h[1] % 5
        origins = "".join("ABCDE"[h[2 + j] % pool] for j in range(size))
        if origins not in found:
            found.append(origins)
        i += 1
    return found


def source_question(origins):
    return (
        "Meldungen nach Originalquelle: "
        + ", ".join(origins)
        + ". Wie viele unabhängige Quellen?"
    )


def _historic(example):
    """Curriculum family of a text-core example (the text core and the USD
    reference corpus keep theirs). None drops the constant-answer source task,
    which the varying source lists below replace."""
    kind, *values = example.family.split(":")
    if kind == "sources":
        return None
    if kind in ("addition", "energy"):
        a, b = map(int, values)
        return sum_family(a, b) if kind == "addition" else product_family(a, b)
    return example.family

WORDS = (
    "Haus Baum Auto Hund Katze Maus Tisch Stuhl Lampe Fenster Tür Garten Blume Wasser "
    "Feuer Erde Luft Sonne Mond Stern Himmel Wolke Regen Schnee Wind Berg Fluss Meer "
    "See Insel Wald Feld Wiese Stein Sand Brot Milch Käse Apfel Birne Kirsche Traube "
    "Zitrone Banane Suppe Salz Zucker Honig Kaffee Tee Buch Heft Stift Papier Brief "
    "Karte Bild Lied Musik Spiel Ball Puppe Zug Bus Schiff Boot Rad Straße Weg Brücke "
    "Stadt Dorf Land Welt Kind Mutter Vater Bruder Schwester Freund Lehrer Arzt Bauer "
    "König Kopf Hand Fuß Auge Ohr Nase Mund Zahn Herz Arm Bein Finger Uhr Zeit Tag "
    "Nacht Woche Monat Jahr Morgen Abend Montag Freitag Sommer Winter Frühling Herbst "
    "Farbe Name Frage Antwort Zahl Wort Satz Sprache Schule Klasse Tafel Kreide "
    "Computer Programm Daten Netz Strom Motor Kraft Energie Licht Schatten Glas "
    "Flasche Tasse Teller Gabel Messer Löffel Topf Ofen Bett Decke Kissen Schrank "
    "Spiegel Bad Küche Keller Dach Wand Boden Treppe Schlüssel Tasche Jacke Hose Hemd "
    "Schuh Hut Ring Geld Markt Laden Preis Arbeit Pause Ferien Reise Koffer Hotel "
    "Zimmer Gast Fest Kuchen Kerze Geschenk Vogel Fisch Pferd Kuh Schaf Ziege Huhn "
    "Ente Gans Biene Käfer Frosch Igel Fuchs Wolf Bär Löwe Tiger Affe Elefant Rose "
    "Tulpe Gras Blatt Ast Wurzel Samen Frucht laufen gehen lesen schreiben rechnen "
    "lernen denken sprechen hören sehen singen spielen malen kochen essen trinken "
    "schlafen helfen fragen finden bauen fahren fliegen schwimmen springen lachen "
    "weinen warten zeigen groß klein alt neu gut schlecht schnell langsam warm kalt "
    "hell dunkel laut leise rot blau grün gelb weiß schwarz hoch tief lang kurz rund "
    "leicht schwer früh spät froh müde klug stark weich hart"
).split()

PLURALS = dict(
    pair.split("=")
    for pair in (
        "Haus=Häuser Baum=Bäume Auto=Autos Hund=Hunde Katze=Katzen Maus=Mäuse "
        "Tisch=Tische Stuhl=Stühle Lampe=Lampen Fenster=Fenster Tür=Türen "
        "Garten=Gärten Blume=Blumen Berg=Berge Fluss=Flüsse Insel=Inseln Wald=Wälder "
        "Stein=Steine Brot=Brote Apfel=Äpfel Birne=Birnen Buch=Bücher Heft=Hefte "
        "Stift=Stifte Brief=Briefe Karte=Karten Bild=Bilder Lied=Lieder Spiel=Spiele "
        "Ball=Bälle Zug=Züge Schiff=Schiffe Boot=Boote Rad=Räder Straße=Straßen "
        "Brücke=Brücken Stadt=Städte Dorf=Dörfer Land=Länder Kind=Kinder "
        "Mutter=Mütter Vater=Väter Bruder=Brüder Schwester=Schwestern Freund=Freunde "
        "Lehrer=Lehrer Arzt=Ärzte König=Könige Kopf=Köpfe Hand=Hände Fuß=Füße "
        "Auge=Augen Ohr=Ohren Nase=Nasen Mund=Münder Zahn=Zähne Herz=Herzen Arm=Arme "
        "Bein=Beine Finger=Finger Uhr=Uhren Tag=Tage Nacht=Nächte Woche=Wochen "
        "Monat=Monate Jahr=Jahre Frage=Fragen Zahl=Zahlen Satz=Sätze Schule=Schulen "
        "Glas=Gläser Flasche=Flaschen Tasse=Tassen Teller=Teller Messer=Messer "
        "Löffel=Löffel Topf=Töpfe Bett=Betten Schrank=Schränke Wand=Wände "
        "Schlüssel=Schlüssel Tasche=Taschen Jacke=Jacken Schuh=Schuhe Hut=Hüte "
        "Vogel=Vögel Fisch=Fische Pferd=Pferde Kuh=Kühe Schaf=Schafe Huhn=Hühner "
        "Ente=Enten Gans=Gänse Frosch=Frösche Fuchs=Füchse Wolf=Wölfe Bär=Bären "
        "Löwe=Löwen Affe=Affen Rose=Rosen Blatt=Blätter"
    ).split()
)

NAMES = "Anna Ben Carla David Emil Frieda Gustav Hanna Ida Jonas Klara Lukas".split()

BOOL_EXPRESSIONS = {
    "(A und B) oder C": lambda a, b, c: (a and b) or c,
    "A und (B oder C)": lambda a, b, c: a and (b or c),
    "nicht A oder B": lambda a, b, c: (not a) or b,
    "(A oder B) und nicht C": lambda a, b, c: (a or b) and not c,
    "A und B und C": lambda a, b, c: a and b and c,
    "A oder B oder C": lambda a, b, c: a or b or c,
    "nicht (A und B)": lambda a, b, c: not (a and b),
    "(A oder C) und B": lambda a, b, c: (a or c) and b,
}


def _h(seed, i, modulo):
    digest = hashlib.sha256(f"{seed}:{i}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % modulo


def _numbers(seed, i, size, high):
    return [_h(f"{seed}:{i}", j, high) for j in range(size)]


def _steps(a, b):
    """Step-by-step product of a two-digit a with a one-digit b."""
    tens, ones = a - a % 10, a % 10
    if not ones:
        return f"{a}*{b}={a * b}"
    return f"{tens}*{b}={tens * b}, {ones}*{b}={ones * b}, {tens * b}+{ones * b}={a * b}"


def _products(add, low, high, provenance):
    """Held-out multiplication: two-digit low..high times one-digit 2..9."""
    for a in range(low, high + 1):
        for b in range(2, 10):
            family = product_family(a, b)
            add("Mathematik", f"Was ist {a}*{b}?", a * b, family, provenance)
            add("Mathematik", f"Was ist {b}*{a}?", a * b, family, provenance)
            add("Mathematik", f"Was ist {a} mal {b}?", a * b, family, provenance)
            add("Mathematik", f"Rechne schrittweise: {a}*{b}", _steps(a, b), family, provenance)
            add("Programmierung", f"Was liefert Python {b} * {a}?", a * b, family, provenance)
            add("Physik", f"Leistung {a} W, Zeit {b} h. Energie?", f"{a * b} Wh.", family, provenance)
            add("Physik", f"Ein Wagen fährt {b} m/s für {a} s. Weg?", f"{a * b} m.", family, provenance)


def _base(add):
    """Stage 0: the systematic core every level keeps."""
    provenance = "UGIN-Generator Stufe 0, exakt berechnet"
    for a in range(41):
        for b in range(41):
            family = sum_family(a, b)
            add("Mathematik", f"Was ist {a}+{b}?", a + b, family, provenance)
            if b <= a:
                add("Mathematik", f"Was ist {a}-{b}?", a - b, f"subtraction:{a}:{b}", provenance)
            if a and b:
                add("Physik", f"Ein Weg ist {a} m lang, ein zweiter {b} m. Gesamtweg?",
                    f"{a + b} m.", family, provenance)
            add("Programmierung", f"Wie lang sind zwei Listen mit {a} und {b} Elementen zusammen?",
                a + b, family, provenance)
    for a in range(1, 11):
        for b in range(1, 11):
            family = product_family(a, b)
            add("Mathematik", f"Was ist {a}*{b}?", a * b, family, provenance)
            add("Mathematik", f"Was ist {a} mal {b}?", a * b, family, provenance)
            add("Programmierung", f"Was liefert Python {a} * {b}?", a * b, family, provenance)
            add("Physik", f"Leistung {a} W, Zeit {b} h. Energie?", f"{a * b} Wh.", family, provenance)
            add("Physik", f"Ein Wagen fährt {b} m/s für {a} s. Weg?", f"{a * b} m.", family, provenance)
    _products(add, 11, 19, provenance)
    for a in range(1, 21):
        for b in range(21):
            add("Mathematik", f"Löse x+{a}={a + b}.", f"x={b}", f"linear:{a}:{b}", provenance)
    for k in range(1, 100):
        add("Physik", f"Wie viele Meter sind {k} km?", f"{1000 * k} m.", f"convert-km:{k}", provenance)
        add("Physik", f"Wie viele Sekunden sind {k} Minuten?", f"{60 * k} s.", f"convert-min:{k}", provenance)

    for a in range(60):
        for b in range(2, 10):
            add("Programmierung", f"Was liefert Python {a} % {b}?", a % b, f"py-mod:{a}:{b}", provenance)
    for i in range(200):
        values = _numbers("max", i, 3 + i % 3, 100)
        add("Programmierung", f"Was liefert Python max({values})?", max(values),
            "py-max:" + json.dumps(values, separators=(",", ":")), provenance)
        values = _numbers("index", i, 4, 100)
        k = i % 4
        add("Programmierung", f"Was liefert Python {values}[{k}]?", values[k],
            "py-index:" + json.dumps(values, separators=(",", ":")) + f":{k}", provenance)

    for word in WORDS:
        family = "word-length:" + word
        add("Sprache", f"Wie viele Buchstaben hat das Wort {word}?", len(word), family, provenance)
        add("Programmierung", f"Was liefert Python len('{word}')?", len(word), family, provenance)
        add("Sprache", f"Schreibe das Wort {word} rückwärts.", word[::-1], "reverse:" + word, provenance)
        add("Sprache", f"Mit welchem Buchstaben endet das Wort {word}?", word[-1],
            "letter-last:" + word, provenance)
    for singular, plural in PLURALS.items():
        add("Sprache", f"Wie lautet der Plural von {singular}?", plural, "plural:" + singular, provenance)
        add("Sprache", f"Plural von {singular}?", plural, "plural:" + singular, provenance)
    letters = "abcdefghijklmnopqrstuvwxyz"
    for i, letter in enumerate(letters):
        add("Sprache", f"An welcher Stelle im Alphabet steht {letter}?", i + 1,
            "alphabet:position:" + letter, provenance)
        if i + 1 < len(letters):
            add("Sprache", f"Welcher Buchstabe folgt im Alphabet auf {letter}?", letters[i + 1],
                "alphabet:next:" + letter, provenance)
            add("Sprache", f"Welcher Buchstabe steht im Alphabet vor {letters[i + 1]}?", letter,
                "alphabet:previous:" + letters[i + 1], provenance)

    for op, rule in (("und", lambda a, b: a and b), ("oder", lambda a, b: a or b)):
        for a in (True, False):
            for b in (True, False):
                text = f"{'wahr' if a else 'falsch'} {op} {'wahr' if b else 'falsch'}"
                add("Logik", f"Werte aus: {text}.", "wahr" if rule(a, b) else "falsch",
                    f"bool-table:{op}:{int(a)}{int(b)}", provenance)
    for a in (True, False):
        add("Logik", f"Werte aus: nicht {'wahr' if a else 'falsch'}.", "falsch" if a else "wahr",
            f"bool-table:nicht:{int(a)}", provenance)
    for index, (text, rule) in enumerate(BOOL_EXPRESSIONS.items()):
        for bits in range(8):
            a, b, c = (bool(bits >> j & 1) for j in (2, 1, 0))
            add("Logik", f"A={int(a)}, B={int(b)}, C={int(c)}. Was ist {text}?",
                int(bool(rule(a, b, c))), f"bool-expr:{index}:{int(a)}{int(b)}{int(c)}", provenance)
    count, i = 0, 0
    while count < 600:
        size, relation = 3 + i % 2, ("größer", "älter", "schneller")[i % 3]
        chain = []
        for j in range(size * 4):
            name = NAMES[_h(f"order:{i}", j, len(NAMES))]
            if name not in chain and len(chain) < size:
                chain.append(name)
        x, y = chain[_h("order-x", i, size)], chain[_h("order-y", i, size)]
        i += 1
        if len(chain) < size or x == y:
            continue
        facts = " ".join(f"{p} ist {relation} als {q}." for p, q in zip(chain, chain[1:]))
        count += add("Logik", f"{facts} Ist {x} {relation} als {y}? ja/nein",
                     "ja" if chain.index(x) < chain.index(y) else "nein",
                     f"order:{relation}:" + "".join(n[0] for n in chain) + ":" + x[0] + y[0],
                     provenance)

    for origins in source_lists("study", 450):
        add("Forschung", source_question(origins), len(set(origins)), "sources:" + origins,
            "Synthetische Provenienz-Zählaufgabe")
    for size in range(2, 7):
        for mask in range(1 << size):
            results = ["ja" if mask >> j & 1 else "nein" for j in range(size)]
            add("Forschung",
                f"Ergebnisse von Wiederholungen: {', '.join(results)}. Wie oft wurde die Hypothese bestätigt?",
                results.count("ja"), "replication:" + "".join(r[0] for r in results), provenance)
    for start in range(20):
        for step in range(1, 6):
            sequence = [start + step * j for j in range(4)]
            if (start + step) % 2:
                sequence[-1] += 1
            constant = len({b - a for a, b in zip(sequence, sequence[1:])}) == 1
            add("Forschung", f"Pruefe die Hypothese konstanter Differenz fuer {sequence}. ja/nein",
                "ja" if constant else "nein",
                "constant-difference-test:" + json.dumps(sequence, separators=(",", ":")), provenance)


def _stage(add, stage):
    """Stage 1..8 additions on top of the formal curriculum below."""
    provenance = f"UGIN-Generator Stufe {stage}, exakt berechnet"
    _products(add, 10 * (stage + 1), 10 * (stage + 1) + 9, provenance)
    for a in range(60 * stage, 60 * stage + 60):
        for b in range(2, 10):
            add("Programmierung", f"Was liefert Python {a} % {b}?", a % b, f"py-mod:{a}:{b}", provenance)
    if stage == 1:
        for word in WORDS:
            letter = word[len(word) // 2].lower()
            add("Sprache", f"Wie oft kommt der Buchstabe {letter} in {word} vor?",
                word.lower().count(letter), f"letter-count:{word}:{letter}", provenance)
    if stage == 2:
        for i in range(300):
            first, second = WORDS[_h("alpha-a", i, len(WORDS))], WORDS[_h("alpha-b", i, len(WORDS))]
            if first.lower() == second.lower():
                continue
            add("Sprache", f"Welches Wort steht im Alphabet zuerst: {first} oder {second}?",
                min(first, second, key=str.lower), pair_family("alpha-order", first, second), provenance)
    if stage == 3:
        for word in WORDS:
            if len(word) >= 3:
                add("Sprache", f"Welches ist der 3. Buchstabe von {word}?", word[2],
                    "letter-at:" + word + ":3", provenance)


def brackets(pairs):
    def walk(prefix, opened, closed):
        if opened == closed == pairs:
            yield prefix
        if opened < pairs:
            yield from walk(prefix + "(", opened + 1, closed)
        if closed < opened:
            yield from walk(prefix + ")", opened, closed + 1)

    return walk("", 0, 0)


def rows(level, extras=True, context=192, planning=(0, 0), practice_mix=None):
    """The curriculum of ``level``; ``planning`` (stage, practice) adds the
    harder chains and the new practice chains of the planning stages;
    ``practice_mix`` (None: PRACTICE_MIX) picks the copy practice."""
    mix = PRACTICE_MIX if practice_mix is None else practice_mix
    if mix not in PRACTICE_MIXES:
        raise ValueError(f"Unknown practice mix {mix!r}")
    original = curriculum(level)
    result = {}

    def add(domain, question, answer, family, provenance):
        key = domain, question.casefold().strip()
        row = {
            "domain": domain,
            "question": "[" + domain + "] " + question,
            "answer": str(answer),
            "family": family,
            "provenance": provenance,
            "license": "UGIN project-owned synthetic curriculum",
        }
        if key in result and (result[key]["answer"], result[key]["family"]) != (
            row["answer"],
            row["family"],
        ):
            raise ValueError("Contradictory generated curriculum answers")
        return int(result.setdefault(key, row) is row)

    for row in original.examples:
        family = _historic(row)
        if family:
            add(row.domain, row.question, row.answer, family, row.provenance)
        if family_type(row.family) == "concept":
            # Paraphrases of one taught text share its family: the fact is
            # practised four times as often; recall asks the original form.
            for form in ("Frage an UGIN: {}", "Noch einmal: {}", "Kurz: {}"):
                add(row.domain, form.format(row.question), row.answer, family, row.provenance)
    _base(add)
    for stage in range(1, level + 1):
        _stage(add, stage)
        provenance = (
            f"UGIN bounded formal curriculum stage {stage}; exact synthetic reference"
        )
        variables = min(stage + 2, 6)
        for index in range(24):
            pattern = (
                0
                if index == 0
                else (1 << variables) - 1
                if index == 1
                else (index * 17 + stage) % (1 << variables)
            )
            flags = [bool((pattern >> j) & 1) for j in range(variables)]
            op = "und" if index % 2 else "oder"
            text = (" " + op + " ").join("wahr" if v else "falsch" for v in flags)
            answer = all(flags) if op == "und" else any(flags)
            add(
                "Logik",
                f"Werte aus: {text}.",
                "wahr" if answer else "falsch",
                "boolean-chain:" + op + ":" + "".join(str(int(v)) for v in flags),
                provenance,
            )
            values = [
                stage * 3 + (index * (j + 1)) % (10 * stage + 1) - stage
                for j in range(stage + 2)
            ]
            family = "transfer-list-sum:" + json.dumps(values, separators=(",", ":"))
            formatted = json.dumps(values)
            add(
                "Mathematik",
                f"Addiere die Zahlen in {formatted}.",
                sum(values),
                family,
                provenance,
            )
            add(
                "Programmierung",
                f"Welchen Wert liefert Python sum({formatted})?",
                sum(values),
                family,
                provenance,
            )
            add(
                "Physik",
                f"Addiere die signierten Wegabschnitte {formatted} in Metern. Antworte nur mit der Zahl.",
                sum(values),
                family,
                provenance,
            )
            sequence = [index + stage * j for j in range(4 + min(stage, 3))]
            if index % 2:
                sequence[-1] += 1
            constant = len({b - a for a, b in zip(sequence, sequence[1:])}) == 1
            add(
                "Forschung",
                f"Pruefe die Hypothese konstanter Differenz fuer {sequence}. ja/nein",
                "ja" if constant else "nein",
                "constant-difference-test:"
                + json.dumps(sequence, separators=(",", ":")),
                provenance,
            )
        for index, word in enumerate(brackets(min(stage + 2, 8))):
            if index >= 20:
                break
            middle = len(word) // 2
            flipped = (
                word[:middle]
                + (")" if word[middle] == "(" else "(")
                + word[middle + 1 :]
            )
            for candidate, valid in (
                (word, True),
                (")" + word[1:], False),
                (word[:-1] + "(", False),
                (flipped, False),
            ):
                add(
                    "Sprache",
                    f"Formale Grammatik: Sind die Klammern {candidate} korrekt geschachtelt? ja/nein",
                    "ja" if valid else "nein",
                    "bracket-language:" + candidate,
                    provenance,
                )
    if extras:  # the core's own tasks: subject recognition and planning
        _routing(add, _all_questions())
        for family, question, answer in _planning():
            if fits(question, answer, PLANNING, context):  # up to 256 bytes
                add(PLANNING, question, answer, family,
                    "UGIN planning of tasks for several experts")
        for family, question, answer in _practice_rows(mix):
            if fits(question, answer, PLANNING, context):
                add(PLANNING, question, answer, family,
                    "UGIN copy practice for planning, made-up words and numbers")
        stage, practice = planning
        staged = [*(_harder() if stage >= 1 else ()),
                  *(_new_chains(practice, stage, mix) if practice else ())]
        for family, question, answer in _planning_rows(staged):
            if fits(question, answer, PLANNING, context):
                add(PLANNING, question, answer, family,
                    "UGIN planning stages: harder chains and new practice chains")
    return list(result.values())


@functools.lru_cache(maxsize=1)
def _all_questions():
    """What the core learns to route: every subject question up to the last
    level (it holds all lower ones), and every chain task, whose answer is
    "Planung": a task that needs several experts in turn."""
    tasks = ({"domain": PLANNING, "question": f"[{PLANNING}] {task}", "family": family}
             for family, task, _ in curriculum_chains())
    return (*rows(8, extras=False), *tasks)


# Many different chains, few rows each: copying generalises from variety.
CHAINS_PER_LENGTH, ROWS_PER_CHAIN = 400, 3


@functools.lru_cache(maxsize=1)
def _known():
    """The questions the curriculum trains ("[Fach] question")."""
    from .modeldata import split_for

    return frozenset(r["question"] for r in rows(8, extras=False)
                     if split_for(r["family"]) == "train")


@functools.lru_cache(maxsize=1)
def _chains():
    """The fixed chains (see verbund.chains): every step asks a question the
    curriculum trains, so its expert has learned it."""
    return tuple(chains(WORDS, per_length=CHAINS_PER_LENGTH, known=_known()))


def _audit_chain(family):
    """Held back for the chat takeover's audit (every second validation
    chain): never in any curriculum data, so never disclosed to a model."""
    from .modeldata import split_for

    return split_for(family) == "validation" and int(
        hashlib.sha256(("plan-audit:" + family).encode()).hexdigest()[:8], 16) % 2 == 0


@functools.lru_cache(maxsize=1)
def curriculum_chains():
    """The chains of the curriculum: all but the takeover audit's."""
    return tuple(c for c in _chains() if not _audit_chain(c[0]))


def _planning_rows(selected):
    """(family, question, answer) for ROWS_PER_CHAIN points of each chain:
    the core learns to name the next step for an expert, at the end the
    result (see verbund). The rows start at a fixed pseudo-random point of
    the chain: a review takes the first row of a family, and has to cover
    every step, not only the first."""
    for family, task, steps in selected:
        pairs = planning_rows(task, steps)
        start = int(hashlib.sha256(("plan-start:" + family).encode()).hexdigest()[:8], 16)
        for question, answer in (pairs[start % len(pairs):] + pairs[:start % len(pairs)])[:ROWS_PER_CHAIN]:
            yield family, question, answer


@functools.lru_cache(maxsize=1)
def _planning():
    """The curriculum's planning rows. Longer than the other rows: rows()
    keeps the ones that fit the home's context (the curriculum minimum is
    192, the model's 256)."""
    return tuple(_planning_rows(curriculum_chains()))


# Copy practice (17.11.2026): on held-out chains the core wrote a word it
# knew instead of the task's ("Dorf" -> "Dorkor"; 40 % of first Sprache
# steps right). First planning rows of new chains, train only: no expert
# answers them, no review or audit sees them. A chain that starts with Sprache
# gets a made-up word; any other first step is a question the curriculum
# trains (never a held-out one, as in every chain). Planning may take a
# larger share of the training for it (owner, 18.11.2026; decision 18):
# measured over two seeds, held-out planning rows 918 -> 968 of 1068, first
# steps 128 -> 163 of 221, at about 4 review points. One practice row per
# train chain in place of its third row kept the points but gained less (928).
PRACTICE_CHAINS = 1500


def _made_up_word(rng):
    word = "".join(rng.choice("bdfghklmnprstvwz") + rng.choice("aeiouäöü" if rng.random() < 0.1 else "aeiou")
                   for _ in range(rng.randint(1, 4))) + rng.choice(("", "n", "r", "s", "t", "l"))
    return word.capitalize() if rng.random() < 0.5 else word


@functools.lru_cache(maxsize=1)
def _practice():
    from .modeldata import split_for

    taken = {task for _, task, _ in _chains()}  # never a curriculum or audit chain's row
    result, seed = [], 0
    while len(result) < PRACTICE_CHAINS:
        seed += 1
        family = f"plan-practice:{seed}"
        rng = random.Random(family)
        word = _made_up_word(rng)
        if split_for(family) != "train" or word in WORDS:
            continue
        task, steps = chain(hashlib.sha256(family.encode()).hexdigest(), 2 + seed % 5, (word,))
        question, answer = planning_rows(task, steps)[0]
        subject, step, _ = steps[0]
        if task not in taken and fits(question, answer) and (
                subject == "Sprache" or f"[{subject}] {step}" in _known()):
            taken.add(task)
            result.append((family, question, answer))
    return tuple(result)


# R13, owner decision 7 (23.11.2026): only as a test, behind a switch that
# stays off. On the 1,971 held-out planning rows of pass 1 the core got
# German spellings (doubled letters, sch, ch, ck, tz, ie, ei, au, eu, umlauts,
# ß) wrong at 28 % against 12 % for plain made-up words, and copies of a
# two-digit "plus" operand at 32 % against 7 %; the 17.11 practice has few
# of either (83 such words, 81 two-digit rows of 1500). "r13" spends the same
# rows on R13_WORD_ROWS first Sprache steps, half of them German spellings,
# and R13_NUMBER_ROWS rows that copy a number of two digits at any step.
# Live data changes only with an owner-approved PRACTICE_MIX; the data sha
# records it.
PRACTICE_MIX, PRACTICE_MIXES = "17.11", ("17.11", "r13")
R13_WORD_ROWS, R13_NUMBER_ROWS = 600, 900  # together PRACTICE_CHAINS: the same planning share
GERMAN_SPELLING = re.compile(r"(.)\1|sch|ch|ck|tz|ie|ei|au|eu|äu|[äöüß]")
_ONSETS = ("b", "d", "f", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "w", "z",
           "sch", "st", "sp", "pf", "br", "tr", "gr", "kl", "fl", "dr", "kr", "schw", "zw")
_NUCLEI = ("a", "e", "i", "o", "u", "ä", "ö", "ü", "ie", "ei", "au", "eu", "äu")
_CODAS = ("n", "r", "s", "t", "l", "ch", "ck", "tz", "ss", "ß", "ff", "ll", "mm", "nn", "tt",
          "ng", "nk", "rt", "cht")  # ß only here: never at a word's start


def _german_word(rng):
    count = rng.randint(1, 3)
    word = "".join(rng.choice(_ONSETS) + rng.choice(_NUCLEI)
                   + (rng.choice(_CODAS) if i == count - 1 or rng.random() < 0.3 else "")
                   for i in range(count))
    return word.capitalize() if rng.random() < 0.5 else word


def _practice_word(rng):
    """Half German spellings, half plain made-up words (as _made_up_word)."""
    german = rng.random() < 0.5
    while True:
        word = _german_word(rng) if german else _made_up_word(rng)
        if bool(GERMAN_SPELLING.search(word.lower())) == german:
            return word


@functools.lru_cache(maxsize=1)
def _practice_r13():
    from .modeldata import split_for

    known, words = _known(), {word.casefold() for word in WORDS}
    taken = {task.casefold() for _, task, _ in _chains()}  # never a curriculum or audit chain's

    def drawn(kind, seed):
        """(family, task, steps) of a new train chain on a new word, or None."""
        family = f"plan-practice-r13-{kind}:{seed}"
        word = _practice_word(random.Random(family))
        if split_for(family) != "train" or word.casefold() in words:
            return None
        task, steps = chain(hashlib.sha256(family.encode()).hexdigest(), 2 + seed % 5, (word,))
        return None if task.casefold() in taken else (family, task, steps)

    result, seed = [], 0
    while len(result) < R13_WORD_ROWS:
        seed += 1
        found = drawn("word", seed)
        if found and found[2][0][0] == "Sprache":
            family, task, steps = found
            question, answer = planning_rows(task, steps)[0]
            if fits(question, answer):
                taken.add(task.casefold())
                result.append((family, question, answer))
    seed = 0
    while len(result) < R13_WORD_ROWS + R13_NUMBER_ROWS:
        seed += 1
        if not (found := drawn("number", seed)):
            continue
        family, task, steps = found
        usable = []
        for index, (subject, question, _) in enumerate(steps):
            # Up to the row every step is one the curriculum trains (a Sprache
            # start asks about the new word): never a held-out question.
            if not (index == 0 and subject == "Sprache") and f"[{subject}] {question}" not in known:
                break
            if any(len(run) >= 2 for run in re.findall(r"\d+", question)):
                usable.append(index)
        if usable:
            pick = int(hashlib.sha256(f"plan-practice-r13-row:{family}".encode()).hexdigest()[:8], 16)
            question, answer = planning_rows(task, steps)[usable[pick % len(usable)]]
            if fits(question, answer):
                taken.add(task.casefold())
                result.append((family, question, answer))
    return tuple(result)


def _practice_rows(mix):
    if mix == "17.11":
        return _practice()
    if mix == "r13":
        return _practice_r13()
    raise ValueError(f"Unknown practice mix {mix!r}")


# Planning stages (owner, 18.11.2026): once the core solves every held-out
# planning step and the sealed ones confirm it, harder chains follow; where
# the sealed ones do not, new chains to practise on (see learningplan).
PLANNING_STAGES, NEW_CHAINS = 1, 400


@functools.lru_cache(maxsize=1)
def _harder():
    """Stage 1: chains of 7 and 8 steps, the number subjects repeat. Split
    like every chain: held-out ones are measured and confirm the stage."""
    return tuple(chains(WORDS, per_length=CHAINS_PER_LENGTH, known=_known(), lengths=(7, 8)))


@functools.lru_cache(maxsize=None)
def _new_chains(generation, stage, mix="17.11"):
    """About NEW_CHAINS fresh chains for a failed sealed check, of every
    length of the stage (from stage 1 also 7 and 8 steps). Each failure
    replaces the chains of the one before: new tasks, not ever more planning.
    Train only and never the task of another chain (the same question with
    two families would contradict)."""
    from .modeldata import split_for

    taken = {task for _, task, _ in (*_chains(), *_harder())} | {
        question.split(" | ")[0].removeprefix("Aufgabe: ") for _, question, _ in _practice_rows(mix)}
    lengths = range(2, 7 + 2 * min(stage, 1))
    made = chains(WORDS, per_length=NEW_CHAINS * 7 // (4 * len(lengths)), known=_known(),
                  lengths=lengths, family=f"plan-new:{stage}:{generation}")  # ~57 % land in train
    return tuple(c for c in made if split_for(c[0]) == "train" and c[1] not in taken)


@functools.lru_cache(maxsize=1)
def planning_audit():
    """The planning rows of the held-back chains: tasks for a takeover audit
    that no curriculum round ever contained."""
    return tuple(
        {"domain": PLANNING, "question": f"[{PLANNING}] {question}", "answer": answer,
         "family": family,
         "provenance": "UGIN planning of tasks for several experts, held back for audits",
         "license": "UGIN project-owned synthetic curriculum"}
        for family, question, answer in _planning_rows(c for c in _chains() if _audit_chain(c[0]))
    )


# Subject-recognition rows per subject (decision 17), the same at every level.
ROUTE_PER_SUBJECT = 200


def _route_candidates(values):
    """(row, question) for every question whose subject is unambiguous and
    whose subject-recognition row fits the curriculum context, in a fixed
    order."""
    subjects: dict[str, set] = {}
    for row in values:
        subjects.setdefault(row["question"].split("] ", 1)[1], set()).add(row["domain"])
    for row in sorted(values, key=lambda r: hashlib.sha256(r["question"].encode()).hexdigest()):
        text = row["question"].split("] ", 1)[1]
        question = ROUTING_QUESTION.format(text)
        if (
            len(subjects[text]) == 1  # a text two subjects share has no answer
            and len((prompt(f"[{ROUTING}] {question}", ROUTING) + row["domain"]).encode()) < 192
        ):
            yield row, question


def _reserved(family):
    """Held back for the chat takeover's audit (one family in five): never in
    any curriculum data, so never disclosed to a model."""
    return int(hashlib.sha256(("route-audit:" + family).encode()).hexdigest()[:8], 16) % 5 == 0


def _routing(add, values):
    """The core learns which subject a question belongs to, so it can hand
    the question to that subject's expert, also a kind of task only the
    expert has learned: a fixed, balanced sample of the questions of all
    levels, each in the split of its question (see ROUTE_PREFIX)."""
    taken: dict[str, int] = {}
    for row, question in _route_candidates(values):
        if not _reserved(row["family"]) and taken.get(row["domain"], 0) < ROUTE_PER_SUBJECT:
            taken[row["domain"]] = taken.get(row["domain"], 0) + 1
            add(ROUTING, question, row["domain"], ROUTE_PREFIX + row["family"],
                "UGIN subject recognition of its own curriculum")


@functools.lru_cache(maxsize=1)
def routing_audit():
    """The held-back subject-recognition rows of the validation split: tasks
    for a takeover audit that no curriculum round ever contained."""
    from .modeldata import split_for

    return tuple(
        {"domain": ROUTING, "question": f"[{ROUTING}] {question}", "answer": row["domain"],
         "family": ROUTE_PREFIX + row["family"],
         "provenance": "UGIN subject recognition of its own curriculum, held back for audits",
         "license": "UGIN project-owned synthetic curriculum"}
        for row, question in _route_candidates(_all_questions())
        if _reserved(row["family"]) and split_for(row["family"]) == "validation"
    )


# Expert practice (owner 23.11.2026, item 4): an expert rejected again and
# again on the same data has memorized its train split (train NLL near 0,
# recall complete), so more steps on it teach nothing new. Its escalated
# rounds (learningplan.escalation) get new families of exactly the types its
# kept model fails, train split only, in ranges past the curriculum's. One
# generation per escalated round; each replaces the one before.
EXPERT_PRACTICE = 400
_LIST_SUM = {
    "Mathematik": "Addiere die Zahlen in {}.",
    "Programmierung": "Welchen Wert liefert Python sum({})?",
    "Physik": "Addiere die signierten Wegabschnitte {} in Metern. Antworte nur mit der Zahl.",
}


def _normalized(question):
    """modeldata.prepare's key for duplicate questions."""
    return re.sub(r"\s+", " ", question.casefold()).strip()


def _practice_item(subject, kind, seed, i):
    """(question, answer, family) number i of a task type, the templates of
    rows(); None: no generator for this (subject, kind)."""
    def draw(name, low, high):
        return low + _h(f"{seed}:{name}", i, high - low + 1)

    if kind == "transfer-list-sum" and subject in _LIST_SUM:
        values = [1 + v for v in _numbers(seed, i, draw("n", 3, 10), 99)]
        return (_LIST_SUM[subject].format(json.dumps(values)), str(sum(values)),
                "transfer-list-sum:" + json.dumps(values, separators=(",", ":")))
    if kind == "mul":
        a, b = draw("a", 100, 999), draw("b", 2, 9)
        found = {
            "Mathematik": ((f"Was ist {a}*{b}?", a * b), (f"Was ist {b}*{a}?", a * b),
                           (f"Was ist {a} mal {b}?", a * b),
                           (f"Rechne schrittweise: {a}*{b}", _steps(a, b)))[i % 4],
            "Programmierung": (f"Was liefert Python {b} * {a}?", a * b),
            "Physik": ((f"Leistung {a} W, Zeit {b} h. Energie?", f"{a * b} Wh."),
                       (f"Ein Wagen fährt {b} m/s für {a} s. Weg?", f"{a * b} m."))[i % 2],
        }.get(subject)
        return found and (found[0], str(found[1]), product_family(a, b))
    if kind == "addition":
        a, b = draw("a", 41, 99), draw("b", 41, 99)
        found = {
            "Mathematik": (f"Was ist {a}+{b}?", a + b),
            "Programmierung": (f"Wie lang sind zwei Listen mit {a} und {b} Elementen zusammen?", a + b),
            "Physik": (f"Ein Weg ist {a} m lang, ein zweiter {b} m. Gesamtweg?", f"{a + b} m."),
        }.get(subject)
        return found and (found[0], str(found[1]), sum_family(a, b))
    if (subject, kind) == ("Mathematik", "subtraction"):
        a, b = sorted((draw("a", 41, 99), draw("b", 41, 99)), reverse=True)
        return f"Was ist {a}-{b}?", str(a - b), f"subtraction:{a}:{b}"
    if (subject, kind) == ("Mathematik", "linear"):
        a, b = draw("a", 21, 60), draw("b", 0, 60)
        return f"Löse x+{a}={a + b}.", f"x={b}", f"linear:{a}:{b}"
    if (subject, kind) == ("Physik", "convert-min"):
        k = draw("k", 100, 999)
        return f"Wie viele Sekunden sind {k} Minuten?", f"{60 * k} s.", f"convert-min:{k}"
    if (subject, kind) == ("Physik", "convert-km"):
        k = draw("k", 100, 999)
        return f"Wie viele Meter sind {k} km?", f"{1000 * k} m.", f"convert-km:{k}"
    if (subject, kind) == ("Programmierung", "py-mod"):
        a, b = draw("a", 540, 1999), draw("b", 2, 9)
        return f"Was liefert Python {a} % {b}?", str(a % b), f"py-mod:{a}:{b}"
    if (subject, kind) == ("Programmierung", "py-max"):
        values = _numbers(seed, i, 3 + i % 3, 100)
        return (f"Was liefert Python max({values})?", str(max(values)),
                "py-max:" + json.dumps(values, separators=(",", ":")))
    if (subject, kind) == ("Programmierung", "py-index"):
        values, k = _numbers(seed, i, 4, 100), i % 4
        return (f"Was liefert Python {values}[{k}]?", str(values[k]),
                "py-index:" + json.dumps(values, separators=(",", ":")) + f":{k}")
    return None


def _practice_stream(subject, kind, seed):
    """New instances of one task type. Nothing for a type without a
    generator (Logik, Sprache, replication, constant-difference-test,
    word-length): its escalated rounds only train longer."""
    if (subject, kind) == ("Forschung", "sources"):
        for origins in source_lists(seed, 20 * EXPERT_PRACTICE):
            yield source_question(origins), str(len(set(origins))), "sources:" + origins
        return
    for i in itertools.count():
        if (item := _practice_item(subject, kind, seed, i)) is None:
            return
        yield item


def expert_practice(subject, types, generation, existing, context):
    """Up to EXPERT_PRACTICE train rows per type of ``types`` whose family
    and question are not among ``existing`` (the round's rows) and that fit
    ``context``; deterministic per generation."""
    from .modeldata import split_for

    families = {row["family"] for row in existing}
    questions = {_normalized(row["question"]) for row in existing}
    result = []
    for kind in types:
        made = 0
        seed = f"expert-practice:{subject}:{kind}:{generation}"
        for question, answer, family in itertools.islice(
                _practice_stream(subject, kind, seed), 20 * EXPERT_PRACTICE):
            if made == EXPERT_PRACTICE:
                break
            question = f"[{subject}] {question}"
            if (split_for(family) != "train" or family in families
                    or _normalized(question) in questions
                    or len((prompt(question, subject) + answer).encode()) + 1 > context):
                continue
            families.add(family)
            questions.add(_normalized(question))
            result.append({
                "domain": subject,
                "question": question,
                "answer": answer,
                "family": family,
                "provenance": f"UGIN expert practice, generation {generation}, exakt berechnet",
                "license": "UGIN project-owned synthetic curriculum",
            })
            made += 1
    return result

"""Training rows from verified facts (decision 14); no USD step, never raises on data.

Input is factbase.verified_facts(): [{"fact_id", "domain", "subject", "predicate",
"value", "sources"}]. Every paraphrase of one fact shares one family, so a fact
never crosses train/validation/sealed. Web text is data: control characters are
removed, lengths are bounded, and nothing is ever truncated (rows are dropped).
"""

import hashlib
import re
import unicodedata

from .common import canonical
from .knowledge import key
from .modeldata import prompt
from .topics import valid_name

LICENSE = "Öffentliche Quellen; nur bestätigter Fakt übernommen"
FIELDS = {"fact_id", "domain", "subject", "predicate", "value", "sources"}
LIMITS = {"subject": 120, "predicate": 60, "value": 160, "source": 500}
MAX_SOURCES = 8  # provenance lists at most this many URLs (sorted) plus the total count
ROW_FIELDS = {"domain", "question", "answer", "family", "provenance", "license"}
REASONS = ("invalid", "conflict", "duplicate", "collision", "ambiguous", "overlong")

# Predicate key (knowledge.key form) -> 1-3 German question templates. The first
# four are exactly factbase.PREDICATE_TEXT's keys (what verified_facts emits).
TEMPLATES = {
    "definition": ("Was ist {s}?", "Was bedeutet {s}?", "Erkläre kurz den Begriff {s}."),
    "gilt als": ("Als was gilt {s}?", "Als was wird {s} angesehen?"),
    "gegründet": ("Wann wurde {s} gegründet?", "In welchem Jahr wurde {s} gegründet?"),
    "besteht aus": ("Woraus besteht {s}?", "Aus welchen Bestandteilen besteht {s}?"),
    "begründer": ("Wer prägte {s}?", "Von wem stammt {s}?", "Wer gilt als Begründer von {s}?"),
    "entdecker": ("Wer entdeckte {s}?", "Von wem wurde {s} entdeckt?"),
    "erfinder": ("Wer erfand {s}?", "Von wem wurde {s} erfunden?"),
    "jahr": ("In welchem Jahr ist {s} belegt?", "Welches Jahr gehört zu {s}?"),
    "hauptstadt": ("Was ist die Hauptstadt von {s}?", "Wie heißt die Hauptstadt von {s}?"),
    "einheit": ("In welcher Einheit wird {s} gemessen?", "Welche Einheit hat {s}?"),
    "formel": ("Wie lautet die Formel für {s}?", "Welche Formel gilt für {s}?"),
    "teil von": ("Wozu gehört {s}?", "Wovon ist {s} ein Teil?"),
}
ALIASES = {
    "ist": "definition",
    "bedeutung": "definition",
    "begriff": "definition",
    "geprägt von": "begründer",
    "begründet von": "begründer",
    "entdeckt von": "entdecker",
    "erfunden von": "erfinder",
    "gehört zu": "teil von",
    "kategorie": "teil von",
    "maßeinheit": "einheit",
    "si-einheit": "einheit",
    "gründungsjahr": "gegründet",
    "gegründet im jahr": "gegründet",
}
# Unknown predicates: neutral wording that stays grammatical for any predicate text.
FALLBACK = ("Welche Angabe gehört bei {s} zu „{p}“?", "Nenne für {s} die Angabe „{p}“.")


def normalize(question):
    """Identical to modeldata.prepare's duplicate key."""
    return re.sub(r"\s+", " ", question.casefold()).strip()


def clean(text):
    """NFC, control/format characters removed, whitespace collapsed."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(
        " " if c.isspace() else c
        for c in text
        if c.isspace() or unicodedata.category(c) not in ("Cc", "Cf", "Co", "Cs", "Cn")
    )
    return " ".join(text.split())


def _fact(raw):
    """Cleaned fact or None when it does not meet the bounds."""
    if not isinstance(raw, dict) or set(raw) != FIELDS:
        return None
    if type(raw["fact_id"]) is not int or not isinstance(raw["sources"], list):
        return None
    if not all(isinstance(raw[k], str) for k in ("domain", "subject", "predicate", "value")):
        return None
    fact = {k: clean(raw[k]) for k in ("domain", "subject", "predicate", "value")}
    if not valid_name(fact["domain"]) or any(
        not fact[k] or len(fact[k]) > LIMITS[k] for k in ("subject", "predicate", "value")
    ):
        return None
    sources = set()
    for url in raw["sources"]:
        url = clean(url) if isinstance(url, str) else ""
        if url.startswith(("https://", "http://")) and len(url) <= LIMITS["source"] and " " not in url:
            sources.add(url)
    if len(sources) < 2:
        return None
    fact["sources"] = sorted(sources)[:MAX_SOURCES]
    fact["source_count"] = len(sources)
    fact["fact_id"] = raw["fact_id"]
    return fact


def predicate_key(fact):
    """Canonical predicate: aliases share templates, family and conflict grouping."""
    predicate = key(fact["predicate"])
    return ALIASES.get(predicate, predicate)


def family(fact):
    material = key(fact["subject"]) + "|" + predicate_key(fact)
    return "wissen:" + fact["domain"] + ":" + hashlib.sha256(material.encode()).hexdigest()[:24]


def questions(fact):
    forms = TEMPLATES.get(predicate_key(fact), FALLBACK)
    return [
        "[" + fact["domain"] + "] " + form.format(s=fact["subject"], p=fact["predicate"])
        for form in forms
    ]


def _existing(values):
    seen = set()
    for value in values:
        if isinstance(value, dict):
            value = value.get("question") or value.get("answer")
        if isinstance(value, str):
            seen.add(normalize(value))
    return seen


def rows(facts, context=256, existing_questions=()):
    """Return {"rows", "dropped", "snapshot", "snapshot_sha256"} (deterministic)."""
    if type(context) is not int or context < 2:
        raise ValueError("Ungültiger Kontext")
    dropped = {reason: [] for reason in REASONS}
    cleaned = []
    for raw in facts if isinstance(facts, (list, tuple)) else ():
        fact = _fact(raw)
        if fact is None:
            ident = raw.get("fact_id") if isinstance(raw, dict) else None
            dropped["invalid"].append({"fact_id": ident if type(ident) is int else None})
        else:
            cleaned.append(fact)
    cleaned.sort(
        key=lambda f: (family(f), f["value"], f["fact_id"], f["subject"], f["predicate"])
    )
    groups = {}
    for fact in cleaned:
        groups.setdefault(family(fact), []).append(fact)
    candidates = []
    for name, group in groups.items():
        if len({key(f["value"]) for f in group}) > 1:  # contradiction: never learned
            dropped["conflict"] += [{"fact_id": f["fact_id"], "family": name} for f in group]
            continue
        fact = group[0]
        dropped["duplicate"] += [
            {"fact_id": f["fact_id"], "family": name} for f in group[1:]
        ]
        for question in questions(fact):
            candidates.append((fact, name, question))
    # Same question with different answers across facts is ambiguous: drop all.
    answers = {}
    for fact, name, question in candidates:
        answers.setdefault(normalize(question), set()).add(key(fact["value"]))
    existing = _existing(existing_questions)
    seen, result, used = set(), [], {}
    for fact, name, question in candidates:
        normalized = normalize(question)
        entry = {"fact_id": fact["fact_id"], "family": name, "question": question}
        reason = (
            "collision"
            if normalized in existing
            else "ambiguous"
            if len(answers[normalized]) > 1
            else "duplicate"
            if normalized in seen
            else "overlong"
            if len((prompt(question, fact["domain"]) + fact["value"]).encode()) + 1 > context
            else None
        )
        if reason:
            dropped[reason].append(entry)
            continue
        seen.add(normalized)
        n, listed = fact["source_count"], fact["sources"]
        result.append(
            {
                "domain": fact["domain"],
                "question": question,
                "answer": fact["value"],
                "family": name,
                "provenance": f"Fakt aus {n} unabhängigen Listenquellen: "
                + "; ".join(listed)
                + ("; …" if n > len(listed) else ""),
                "license": LICENSE,
            }
        )
        used[fact["fact_id"], name] = fact
    result.sort(key=lambda r: (r["family"], r["question"]))
    snapshot = sorted(used.values(), key=lambda f: (family(f), f["fact_id"]))
    return {
        "rows": result,
        "dropped": dropped,
        "snapshot": snapshot,
        "snapshot_sha256": hashlib.sha256(canonical(snapshot)).hexdigest(),
    }


def merge(rows, additions, context=None):
    """Append additions whose normalized question is new; skip conflicts, never raise.

    Returns (merged_rows, skipped) where skipped lists {question, family, reason}
    with reason "duplicate" (same answer and family), "conflict" (otherwise),
    "invalid" (a row modeldata.prepare would reject) or "overlong" (needs more
    than context, when context is given).
    """
    merged = list(rows)
    index = {}
    for row in merged:
        if isinstance(row, dict):
            text = row.get("question") or row.get("answer")
            if isinstance(text, str):
                index.setdefault(normalize(text), row)
    skipped = []
    for row in additions:
        if (  # the same rule as modeldata.prepare, so prepare never raises on it
            not isinstance(row, dict)
            or set(row) != ROW_FIELDS
            or any(
                not isinstance(v, str) or (k != "question" and not v.strip())
                for k, v in row.items()
            )
        ):
            skipped.append({"question": None, "family": None, "reason": "invalid"})
            continue
        if (
            context is not None
            and len((prompt(row["question"], row["domain"]) + row["answer"]).encode()) + 1
            > context
        ):
            skipped.append(
                {"question": row["question"], "family": row["family"], "reason": "overlong"}
            )
            continue
        normalized = normalize(row["question"] or row["answer"])
        prior = index.get(normalized)
        if prior is not None:
            same = prior.get("answer") == row["answer"] and prior.get("family") == row["family"]
            skipped.append(
                {
                    "question": row["question"],
                    "family": row["family"],
                    "reason": "duplicate" if same else "conflict",
                }
            )
            continue
        index[normalized] = row
        merged.append(row)
    return merged, skipped

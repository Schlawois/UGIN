"""Decision 17, the core as manager (owner, 12.11.2026): tasks for several
experts. The core plans one step at a time ("Planung"): it names the next
subject and question, that subject's model answers, the answer goes back to
the core, and so on until the core gives the result. Chains link 2 to 6
subjects; each step is a task form its subject learns in the curriculum and
uses the previous result.

    Buchstaben in Fenster > mal 3 > Weg das m plus 12 m > Python das % 4 >
    Folge das, 4, 5, 6 > wahr und das

Planning only routes and copies (the previous result, numbers and words
of the task); every computation is the experts'.
"""

import functools
import hashlib
import random

from .modelconfig import BOS, EOS, PAD
from .modeldata import prompt

PLANNING = "Planung"
ORDER = ("Sprache", "Mathematik", "Physik", "Programmierung", "Forschung", "Logik")
RESULT = "Ergebnis: "
# A planning row (prompt and answer) fits the core's context.
CONTEXT = 256
# Planner turns: up to 8 subject steps (the harder planning stage) and the result.
MAX_STEPS = 9


def planner_question(task, step, last):
    return f"Aufgabe: {task} | Schritt {step}, zuletzt: {last}"


def parse_planner_question(question):
    """(task, step, last) of a planner_question."""
    head, found, rest = question.partition(" | Schritt ")
    step, comma, last = rest.partition(", zuletzt: ")
    if not (head.startswith("Aufgabe: ") and found and comma and step.isdigit()):
        raise ValueError("Not a planner question")
    return head[len("Aufgabe: "):], int(step), last


def _number(answer):
    return int(answer.split()[0])  # "18 Wh." -> 18


def _step(subject, value, rng, words):
    """(task text, question, answer) of one step on ``value`` (None: the first
    step, with its own numbers)."""
    if subject == "Sprache":
        word = rng.choice(words)
        return f"Buchstaben in {word}", f"Wie viele Buchstaben hat das Wort {word}?", str(len(word))
    if subject == "Logik":
        first, op = rng.choice(("wahr", "falsch")), rng.choice(("und", "oder"))
        other = rng.choice(("wahr", "falsch")) if value is None else (
            "wahr" if value == "ja" else "falsch")
        truth = (first == "wahr", other == "wahr")
        result = all(truth) if op == "und" else any(truth)
        text = f"{first} {op} {other if value is None else 'das'}"
        return text, f"Werte aus: {first} {op} {other}.", "wahr" if result else "falsch"
    x = rng.randint(1, 9) if value is None else _number(value)
    shown = str(x) if value is None else "das"
    if subject == "Mathematik":
        if x <= 10 and rng.random() < 0.5:
            k = rng.randint(2, 9)
            text = f"{x} mal {k}" if value is None else f"mal {k}"
            return text, f"Was ist {x}*{k}?", str(x * k)
        k = rng.randint(1, max(1, min(20, 99 - x)))
        text = f"{x} plus {k}" if value is None else f"plus {k}"
        return text, f"Was ist {x}+{k}?", str(x + k)
    if subject == "Physik":
        if x <= 10:
            k = rng.randint(1, 10)
            return (f"Leistung {shown} W {k} h", f"Leistung {x} W, Zeit {k} h. Energie?",
                    f"{x * k} Wh.")
        k = rng.randint(1, max(1, min(20, 99 - x)))
        return (f"Weg {shown} m plus {k} m",
                f"Ein Weg ist {x} m lang, ein zweiter {k} m. Gesamtweg?", f"{x + k} m.")
    if subject == "Programmierung":
        k = rng.randint(2, 9)
        return f"Python {shown} % {k}", f"Was liefert Python {x} % {k}?", str(x % k)
    if subject == "Forschung":
        step, broken = rng.randint(1, 3), rng.random() < 0.5
        values = [x + step * j for j in range(4)]
        values[-1] += int(broken)
        # The task lists the rest of the sequence: no arithmetic in planning.
        text = f"Folge {shown}, " + ", ".join(map(str, values[1:]))
        return (text, f"Pruefe die Hypothese konstanter Differenz fuer {values}. ja/nein",
                "nein" if broken else "ja")
    raise ValueError(f"No chain step for {subject}")


def chain(seed, length, words):
    """One chain of ``length`` subjects in ORDER (Logik only after Forschung
    or first, since it takes ja/nein); (task, steps) with steps as
    (subject, question, answer). Longer than ORDER (the harder planning
    stage): the number subjects repeat between an optional Sprache start and
    an optional Forschung (> Logik) end."""
    rng = random.Random(seed)
    while length <= len(ORDER):
        subjects = sorted(rng.sample(ORDER, length), key=ORDER.index)
        logic = subjects.index("Logik") if "Logik" in subjects else None
        if logic in (None, 0) or subjects[logic - 1] == "Forschung":
            break
    else:
        head = ["Sprache"] if rng.random() < 0.5 else []
        tail = rng.choice(([], ["Forschung"], ["Forschung", "Logik"]))
        subjects = head + [rng.choice(("Mathematik", "Physik", "Programmierung"))
                           for _ in range(length - len(head) - len(tail))] + tail
    texts, steps, value = [], [], None
    for subject in subjects:
        if subject == "Sprache" and value is not None:
            raise ValueError("Sprache starts a chain")
        text, question, answer = _step(subject, value, rng, words)
        texts.append(text)
        steps.append((subject, question, answer))
        value = answer
    return " > ".join(texts), steps


def planning_rows(task, steps):
    """What the core learns: for every point of the chain the next step, at
    the end the result. (question, answer) pairs."""
    last = "-"
    result = []
    for index, (subject, question, answer) in enumerate(steps):
        result.append((planner_question(task, index + 1, last), f"{subject}: {question}"))
        last = answer
    result.append((planner_question(task, len(steps) + 1, last), RESULT + last))
    return result


def fits(question, answer, domain=PLANNING, context=CONTEXT):
    return len((prompt(f"[{domain}] {question}", domain) + answer).encode()) + 1 <= context


def chains(words, per_length=200, known=None, lengths=range(2, len(ORDER) + 1), family="plan"):
    """The fixed set of chains: per_length per length (2..6), each with a
    family of its own (its split as for every curriculum family). Every step
    asks a question of ``known`` ("[Fach] question" its subject's curriculum
    trains): each step is something its expert has learned, new is the chain.
    And no planning row shows a held-out question and the next one its answer."""
    result, seen = [], set()
    for length in lengths:
        made, seed = 0, 0
        while made < per_length:
            seed += 1
            name = f"{family}:{length}:{seed}"
            task, steps = chain(hashlib.sha256(name.encode()).hexdigest(), length, words)
            if task not in seen and all(fits(q, a) for q, a in planning_rows(task, steps)) and all(
                fits(q, a, subject) and (known is None or f"[{subject}] {q}" in known)
                for subject, q, a in steps
            ):
                seen.add(task)  # one family per task text
                result.append((name, task, steps))
                made += 1
    return result


def run(task, ask, max_steps=MAX_STEPS):
    """Carry out ``task``: ``ask(domain, question)`` answers as the model of
    that domain. The core (PLANNING) names each step, the subject's model
    answers, its answer goes back to the core. (steps, result or None)."""
    last, steps = "-", []
    for step in range(1, max_steps + 1):
        plan = ask(PLANNING, planner_question(task, step, last)).strip()
        if plan.startswith(RESULT):
            return steps, plan[len(RESULT):]
        subject, _, question = plan.partition(": ")
        if subject not in ORDER or not question:
            steps.append((PLANNING, plan, None))
            return steps, None
        last = ask(subject, question).strip() or "-"
        steps.append((subject, question, last))
    return steps, None


def failed_at(done, result, steps):
    """Where a chain went wrong: "Planung" (a wrong step or end) or the
    subject whose answer was wrong; None if it came out right."""
    for (subject, question, answer), (planned, asked, expected) in zip(done, steps):
        if (subject, question) != (planned, asked):
            return PLANNING
        if answer != expected:
            return subject
    return None if len(done) == len(steps) and result == steps[-1][2] else PLANNING


def first_failure(task, steps, ask):
    """failed_at(*run(task, ask), steps) for a chain shorter than MAX_STEPS,
    without the turns after its first deviation: they cannot change it."""
    if len(steps) >= MAX_STEPS:  # run() stops at MAX_STEPS turns: keep its exact verdict
        return failed_at(*run(task, ask), steps)
    last = "-"
    for index, (subject, question, expected) in enumerate(steps, 1):
        if ask(PLANNING, planner_question(task, index, last)).strip() != f"{subject}: {question}":
            return PLANNING
        last = ask(subject, question).strip() or "-"
        if last != expected:
            return subject
    plan = ask(PLANNING, planner_question(task, len(steps) + 1, last)).strip()
    return None if plan == RESULT + steps[-1][2] else PLANNING


# R12, owner decision 9 (23.11.2026): measurement of chains only; chat never
# comes here (its answers are never restricted, Chat.verbund keeps the raw
# plan). Planning only copies, so a plan may only copy: a subject's head or
# the result's, numbers and words of the task and the last answer, and the
# words of the step questions' fixed text.


def _digit(byte):
    return 48 <= byte <= 57


def _letter(byte):
    return 65 <= byte <= 90 or 97 <= byte <= 122 or byte >= 128  # with the bytes of ä, ö, ü, ß


def _runs(data, test):
    """The maximal runs of bytes that pass ``test``."""
    found, current = set(), bytearray()
    for byte in data:
        if test(byte):
            current.append(byte)
        elif current:
            found.add(bytes(current))
            current.clear()
    if current:
        found.add(bytes(current))
    return found


def _trailing(data, test):
    """The run of bytes that pass ``test`` at the end of ``data``."""
    start = len(data)
    while start and test(data[start - 1]):
        start -= 1
    return data[start:]


@functools.lru_cache(maxsize=1)
def template_words():
    """The words of the step questions' own text (_step), whatever the value."""
    rng, found = random.Random(0), set()
    for subject in ORDER:
        values = ((None,) if subject == "Sprache" else (None, "ja", "nein") if subject == "Logik"
                  else (None, "7", "42"))
        for value in values:
            for _ in range(64):
                found |= _runs(_step(subject, value, rng, ("",))[1].encode(), _letter)
    return frozenset(found)


class PlanConstraint:
    """Which next token a plan for ``task`` after ``last`` may take."""

    HEADS = (*(subject.encode() + b": " for subject in ORDER), RESULT.encode())

    def __init__(self, task, last):
        task, last = task.encode(), last.encode()
        self.result = RESULT.encode() + last
        self.numbers = _runs(task, _digit) | _runs(last, _digit)
        self.words = _runs(task, _letter) | _runs(last, _letter) | template_words()
        self._started = {run[:end] for run in self.numbers | self.words for end in range(1, len(run) + 1)}

    def allows(self, out, token):
        """``out``: the plan's bytes so far."""
        if token in (BOS, PAD):
            return False
        head = next((head for head in self.HEADS if out.startswith(head)), None)
        if head is None:
            return token != EOS and any(head.startswith(out + bytes([token])) for head in self.HEADS)
        if head == self.HEADS[-1]:  # the result copies the last answer exactly
            return out == self.result if token == EOS else self.result.startswith(out + bytes([token]))
        body = out[len(head):]
        number, word = _trailing(body, _digit), _trailing(body, _letter)
        # EOS first: 257 would count as a letter byte.
        if token != EOS and _digit(token):
            return (not word or word in self.words) and number + bytes([token]) in self._started
        if token != EOS and _letter(token):
            return (not number or number in self.numbers) and word + bytes([token]) in self._started
        complete = number in self.numbers if number else word in self.words if word else True
        return complete and (token != EOS or bool(body))

    def valid(self, plan):
        data = plan.encode()
        return all(self.allows(data[:i], data[i]) for i in range(len(data))) and self.allows(data, EOS)


def constrained_generate(net, tokens, max_new, constraint, raw=None):
    """Greedy decoding that takes only tokens ``constraint`` allows: the
    unconstrained output (``raw``) up to its first forbidden token, there the
    best allowed one and greedy again from it, until nothing is forbidden. An
    allowed output comes back unchanged without another forward pass. A repair
    loop, so generate itself, which chat uses, stays as it is."""
    import torch

    out, start = list(net.generate(tokens, max_new) if raw is None else raw), 0
    while True:
        wrong = next((i for i in range(start, len(out))
                      if not constraint.allows(bytes(out[:i]), out[i])), None)
        if wrong is None:
            return out
        prefix, text = [*tokens, *out[:wrong]], bytes(out[:wrong])
        with torch.no_grad():
            logits = net(torch.tensor([prefix], device=next(net.parameters()).device))[0, -1].float()
        logits[BOS], logits[PAD] = -torch.inf, -torch.inf
        choice = next((t for t in logits.argsort(descending=True).tolist() if constraint.allows(text, t)),
                      None)
        if choice is None:  # only at the end of the context: the plan ends here
            return out[:wrong]
        left = max_new - wrong - 1
        rest = (net.generate([*prefix, choice], left)
                if choice != EOS and left > 0 and len(prefix) + 1 <= net.config.context else [])
        out, start = [*out[:wrong], choice, *rest], wrong + 1


def _answer(net, domain, question, memo, constrained=False, stats=None):
    """``net``'s answer, generated once per check: greedy decoding gives one
    model the same answer to the same question within a process, and "Kern +
    Experten" repeats the planner turns of "Kern allein"."""
    tokens = [BOS, *prompt(f"[{domain}] {question}", domain).encode()]
    if len(tokens) >= net.config.context:
        return ""
    limit = min(96, net.config.context - len(tokens))
    key = id(net), domain, question
    if key not in memo:
        memo[key] = net.generate(tokens, limit)
    out = memo[key]
    if constrained and domain == PLANNING:
        if (*key, "R12") not in memo:
            task, _, last = parse_planner_question(question)
            memo[(*key, "R12")] = constrained_generate(
                net, tokens, limit, PlanConstraint(task, last), raw=out)
        stats["repaired_turns"] += memo[(*key, "R12")] != out
        out = memo[(*key, "R12")]
    return bytes(t for t in out if t < 256).decode("utf-8", errors="replace")


def chain_outcomes(held, core, experts, count=10, constrained=False, memo=None):
    """check's measurement on loaded models: per length and setup how many of
    the first ``count`` chains of ``held`` (None: all) come out right, where
    the others went wrong first, and each chain's (family, setup, where)."""
    from collections import Counter

    memo = {} if memo is None else memo
    stats = {"repaired_turns": 0}
    report: dict = {}
    failures: dict = {}
    outcomes = []
    for length in range(2, len(ORDER) + 1):
        picked = [c for c in held if len(c[2]) == length][:count]
        for setup, experts_used in (("Kern allein", {}), ("Kern + Experten", experts)):
            right = 0
            for family, task, steps in picked:
                def ask(domain, question):
                    return _answer(experts_used.get(domain, core), domain, question, memo,
                                   constrained, stats)

                where = first_failure(task, steps, ask)
                right += where is None
                failures.setdefault(setup, Counter())[where or "richtig"] += 1
                outcomes.append((family, setup, where))
            report.setdefault(length, {})[setup] = [right, len(picked)]
    return {"per_length": report,
            "first_failure": {setup: dict(found.most_common()) for setup, found in failures.items()},
            "chains": outcomes, "repaired_turns": stats["repaired_turns"]}


def _chain_report(held, core, experts, count=10, constrained=False):
    memo: dict = {}
    raw = chain_outcomes(held, core, experts, count, memo=memo)
    report = {"experts": sorted(experts), "per_length": raw["per_length"],
              "first_failure": raw["first_failure"],
              "goal_three_six_subject_chains": raw["per_length"][len(ORDER)]["Kern + Experten"][0] >= 3}
    if constrained:
        fixed = chain_outcomes(held, core, experts, count, constrained=True, memo=memo)
        report["constrained"] = {
            "per_length": fixed["per_length"], "first_failure": fixed["first_failure"],
            "repaired_turns": fixed["repaired_turns"],
            "hinweis": "Abschreibregel beim Planen (R12): nur diese Messung, nie im Chat; "
                       "das Ziel zählt die Rohwerte."}
    return report


def check(home, count=10, device="cpu", constrained=True, split="validation"):
    """How many held-out chains (validation split, never trained; or the
    sealed one) per length come out right: once with the core answering
    every step, once with each subject's expert; and where the others went
    wrong first. The owner's goal: at least 3 of the six-subject chains
    right. ``constrained`` (on since the R12 gate of 24.11.2026) adds the
    numbers under R12's copy rule; the goal counts the raw ones."""
    from pathlib import Path

    from . import learningplan
    from .modelbundle import load_bundle
    from .modeldata import split_for
    from .studydata import curriculum_chains

    if split not in ("validation", "sealed"):
        raise ValueError("Chains are checked on the validation or the sealed split")
    home = Path(home).resolve()

    def live(folder):
        return learningplan.previous_bundle(
            folder, learningplan.read(folder / "state.json"), learningplan.plan_at(folder))

    def model(path):
        loaded, _ = load_bundle(path)
        return loaded.to(device).eval()

    core = model(live(home))
    experts = {
        folder.name: model(live(folder))
        for folder in sorted((home / "experts").glob("*")) if folder.name in ORDER
        and (folder / "plan.sha256").is_file() and live(folder) is not None
    }

    held = [c for c in curriculum_chains() if split_for(c[0]) == split]
    report = _chain_report(held, core, experts, count, constrained)
    if split != "validation":
        report["split"] = split
    return report

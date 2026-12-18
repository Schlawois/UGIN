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

import hashlib
import random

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


def check(home, count=10, device="cpu"):
    """How many held-out chains (validation split, never trained) per length
    come out right: once with the core answering every step, once with each
    subject's expert; and where the others went wrong first. The owner's
    goal: at least 3 of the six-subject chains right."""
    from collections import Counter
    from pathlib import Path

    import torch

    from . import learningplan
    from .modelbundle import load_bundle
    from .modeldata import split_for
    from .studydata import curriculum_chains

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

    @torch.no_grad()
    def answer(net, domain, question):
        tokens = [256, *prompt(f"[{domain}] {question}", domain).encode()]
        if len(tokens) >= net.config.context:
            return ""
        out = net.generate(tokens, min(96, net.config.context - len(tokens)))
        return bytes(t for t in out if t < 256).decode("utf-8", errors="replace")

    held = [c for c in curriculum_chains() if split_for(c[0]) == "validation"]
    report: dict = {}
    failures: dict = {}
    for length in range(2, len(ORDER) + 1):
        picked = [c for c in held if len(c[2]) == length][:count]
        for setup, experts_used in (("Kern allein", {}), ("Kern + Experten", experts)):
            right = 0
            for _, task, steps in picked:
                def ask(domain, question):
                    return answer(experts_used.get(domain, core), domain, question)

                where = failed_at(*run(task, ask), steps)
                right += where is None
                failures.setdefault(setup, Counter())[where or "richtig"] += 1
            report.setdefault(length, {})[setup] = [right, len(picked)]
    return {"experts": sorted(experts), "per_length": report,
            "first_failure": {setup: dict(found.most_common()) for setup, found in failures.items()},
            "goal_three_six_subject_chains": report[len(ORDER)]["Kern + Experten"][0] >= 3}

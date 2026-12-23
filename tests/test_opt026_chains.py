"""Pass 3, chains: verbund.check asks each question once per model and stops
a chain at its first deviation (denken-1); its report stays that of the code
before, which is copied here as the reference. R12 (owner decision 9): the
check can also measure plans decoded under the copy rule, never in chat."""

import ast
import importlib.util
import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ugin import verbund
from ugin.modelconfig import BOS, EOS, PAD, VOCAB
from ugin.modeldata import prompt
from ugin.verbund import (
    ORDER,
    PLANNING,
    RESULT,
    PlanConstraint,
    _answer,
    _chain_report,
    chain,
    chain_outcomes,
    constrained_generate,
    failed_at,
    first_failure,
    parse_planner_question,
    planner_question,
    planning_rows,
    run,
    template_words,
)

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch

    class ScriptedNet(torch.nn.Module):
        """Ranks the next byte of ``want`` first, that of ``second`` next,
        then EOS, then every token by its number; generate is greedy on the
        same ranking. ``texts``: prompt -> (want, second). A planner prompt
        it does not know ends the chain with the last answer. Counts its
        forward and generate calls."""

        def __init__(self, texts, context=256):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(context=context)
            self.texts = texts
            self.forwards = self.generates = 0

        def ranked(self, values):
            data = bytes(values[1:])
            cut = data.index(b"\nUGIN: ") + len(b"\nUGIN: ")
            asked, done = data[:cut].decode(), data[cut:]
            if asked in self.texts:
                texts = self.texts[asked]
            elif asked.startswith(f"Fach: {PLANNING}\n"):
                question = asked.split(f"[{PLANNING}] ", 1)[1].rsplit("\nUGIN: ", 1)[0]
                texts = (RESULT + parse_planner_question(question)[2], None)
            else:
                texts = ("?", None)
            found = [(text[len(done)] if len(text) > len(done) else EOS)
                     for text in (t.encode() for t in texts if t is not None) if text.startswith(done)]
            return [*found, EOS]

        def forward(self, tokens):
            self.forwards += 1
            logits = torch.zeros(1, tokens.shape[1], VOCAB)
            logits[0, -1] = -torch.arange(VOCAB, dtype=torch.float32) / VOCAB
            for score, token in reversed(list(zip((3.0, 2.0, 1.0), self.ranked(tokens[0].tolist())))):
                logits[0, -1, token] = score
            return logits

        def generate(self, tokens, max_new):
            self.generates += 1
            values = list(tokens)
            for _ in range(min(max_new, self.config.context - len(values) + 1)):
                values.append(self.ranked(values)[0])
                if values[-1] == EOS:
                    break
            return values[len(tokens):]


class TableNet:
    """A bundle's model at token level: the answer its table holds for the
    prompt, "?" otherwise."""

    def __init__(self, table, context=256):
        self.config = SimpleNamespace(context=context)
        self.table = table
        self.generated = []

    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, tokens, max_new):
        self.generated.append(tuple(tokens))
        return [*self.table.get(bytes(tokens[1:]).decode(), "?").encode(), EOS][:max_new]


def tables(held):
    """The core's and each expert's answers, some wrong by a fixed rule."""
    core, experts = {}, {subject: {} for subject in ORDER}
    for n, (_, task, steps) in enumerate(held):
        for i, (question, answer) in enumerate(planning_rows(task, steps)):
            core[prompt(f"[{PLANNING}] {question}", PLANNING)] = answer if (n + i) % 9 else answer + "x"
        for i, (subject, question, answer) in enumerate(steps):
            key = prompt(f"[{subject}] {question}", subject)
            core[key] = answer if (n + i) % 5 else "0"
            experts[subject][key] = answer if (n * 3 + i) % 11 else "1"
    return core, experts


def old_check_loop(held, core, experts, count):
    """verbund.check of 022ed36 after loading the bundles, verbatim."""
    def answer(net, domain, question):
        tokens = [BOS, *prompt(f"[{domain}] {question}", domain).encode()]
        if len(tokens) >= net.config.context:
            return ""
        out = net.generate(tokens, min(96, net.config.context - len(tokens)))
        return bytes(t for t in out if t < 256).decode("utf-8", errors="replace")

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


def held_chains():
    from ugin.modeldata import split_for
    from ugin.studydata import curriculum_chains

    return [c for c in curriculum_chains() if split_for(c[0]) == "validation"]


def checked(home, nets, **kwargs):
    """verbund.check on stub models: ``nets`` maps a bundle folder to its model."""
    from ugin import learningplan, verbund

    kwargs.setdefault("constrained", False)  # table stubs have no logits for R12

    with mock.patch.object(learningplan, "read", lambda path: {}), \
            mock.patch.object(learningplan, "plan_at", lambda folder: None), \
            mock.patch.object(learningplan, "previous_bundle", lambda folder, state, plan: folder), \
            mock.patch("ugin.modelbundle.load_bundle", lambda path: (nets[Path(path)], None)):
        return verbund.check(home, **kwargs)


def scripted(task, steps, seed):
    """A transcript from a seed: planner and expert turns, right or wrong."""
    rng = random.Random(seed)

    def ask(domain, question):
        if domain == PLANNING:
            step = int(question.split(" | Schritt ")[1].split(",")[0])
            subject, asked, _ = steps[min(step, len(steps)) - 1]
            right = f"{subject}: {asked}" if step <= len(steps) else RESULT + steps[-1][2]
            return rng.choice((
                right, right, right, right, right, f"  {right}\n",
                f"{rng.choice(ORDER)}: {asked}", f"{subject}: {asked} x", "Foo: x",
                f"{subject}:", f"{subject}: ", f"{subject}-{asked}",
                RESULT + steps[-1][2], RESULT + "7", f"{subject}: {asked}"))
        expected = next((answer for subject, q, answer in steps if (subject, q) == (domain, question)),
                        "5")
        return rng.choice((expected, expected, expected, f" {expected} ", "x" + expected, "", "  "))
    return ask


class FirstFailureTests(unittest.TestCase):
    def test_first_failure_matches_run_and_failed_at(self):
        outcomes, saved = Counter(), 0
        for seed in range(20_000):
            task, steps = chain(f"denken-1:{seed}", 2 + seed % 7, ("Fenster", "Dorf", "Sonne"))
            calls = []

            def counted(ask):
                def inner(domain, question):
                    calls.append(domain)
                    return ask(domain, question)
                return inner

            old = failed_at(*run(task, counted(scripted(task, steps, seed))), steps)
            before = len(calls)
            new = first_failure(task, steps, counted(scripted(task, steps, seed)))
            self.assertEqual(new, old, (seed, task))
            self.assertLessEqual(len(calls) - before, before)
            saved += 2 * before - len(calls)
            outcomes[old] += 1
        self.assertGreater(outcomes[None], 100)
        self.assertGreater(outcomes[PLANNING], 100)
        self.assertGreaterEqual(len(outcomes), 2 + len(ORDER))
        self.assertGreater(saved, 0)

    def test_check_report_is_unchanged_with_fewer_generations(self):
        held = held_chains()
        core_table, expert_tables = tables(held)
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder).resolve()
            nets = {home: TableNet(core_table)}
            for subject in ORDER[:-1]:  # one subject without an expert
                (home / "experts" / subject).mkdir(parents=True)
                (home / "experts" / subject / "plan.sha256").write_text("x")
                nets[home / "experts" / subject] = TableNet(expert_tables[subject])
            new = checked(home, nets, count=10)
        old_core = TableNet(core_table)
        old_experts = {subject: TableNet(expert_tables[subject]) for subject in ORDER[:-1]}
        old = old_check_loop(held, old_core, old_experts, 10)
        self.assertEqual(new, old)
        self.assertEqual(json.dumps(new), json.dumps(old))
        self.assertEqual(new["experts"], sorted(ORDER[:-1]))
        self.assertGreater(sum(new["first_failure"]["Kern + Experten"].values()), 0)
        # Every chain is measured, some right and some wrong in both setups.
        for setup in ("Kern allein", "Kern + Experten"):
            found = new["first_failure"][setup]
            self.assertEqual(sum(found.values()), 50)
            self.assertGreater(found.get("richtig", 0), 0)
            self.assertGreater(found.get(PLANNING, 0), 0)
        generated = [net.generated for net in nets.values()]
        before = [old_core.generated, *(net.generated for net in old_experts.values())]
        for calls in generated:  # no model generates the same prompt twice
            self.assertEqual(len(calls), len(set(calls)))
        self.assertLess(sum(map(len, generated)), sum(map(len, before)))


def plan_prompt(task, step, last):
    return prompt(f"[{PLANNING}] {planner_question(task, step, last)}", PLANNING)


def masked_generate(net, tokens, max_new, constraint):
    """The copy rule inside the greedy loop, full forward passes: what the
    repair loop must equal."""
    values, text = list(tokens), b""
    with torch.no_grad():
        for _ in range(min(max_new, net.config.context - len(values) + 1)):
            logits = net(torch.tensor([values]))[0, -1].float()
            logits[BOS], logits[PAD] = -torch.inf, -torch.inf
            token = next((t for t in logits.argsort(descending=True).tolist()
                          if constraint.allows(text, t)), None)
            if token is None:
                break
            values.append(token)
            if token == EOS:
                break
            text += bytes([token])
    return values[len(tokens):]


class CopyRuleTests(unittest.TestCase):
    """R12: what a plan may copy."""

    def valid(self, task, last, plan):
        return PlanConstraint(task, last).valid(plan)

    def test_template_words_are_the_fixed_step_texts(self):
        self.assertEqual({word.decode() for word in template_words()}, set(
            "Buchstaben Differenz Ein Energie Gesamtweg Hypothese Leistung Pruefe Python W Was Weg "
            "Werte Wie Wort Zeit aus das die ein falsch fuer h hat ist ja konstanter lang liefert m "
            "nein oder und viele wahr zweiter".split()))

    def test_every_reference_plan_passes(self):
        from ugin.studydata import _chains, _harder, _new_chains, _planning_rows, rows

        plans = [(r["question"].removeprefix(f"[{PLANNING}] "), r["answer"])
                 for r in rows(0, context=256) if r["domain"] == PLANNING]
        self.assertGreater(len(plans), 6000)  # every split, practice too
        plans += [(q, a) for _, q, a in _planning_rows((*_harder(), *_new_chains(1, 0)))]
        plans += [pair for _, task, steps in _chains() for pair in planning_rows(task, steps)]
        rejected = []
        for question, answer in plans:
            task, _, last = parse_planner_question(question)
            if not self.valid(task, last, answer):
                rejected.append((question, answer))
        self.assertEqual(rejected, [])

    def test_planner_question_round_trip(self):
        from ugin.studydata import curriculum_chains

        for _, task, steps in curriculum_chains():
            last = "-"
            for index, (_, _, answer) in enumerate(steps, 1):
                question = planner_question(task, index, last)
                self.assertEqual(parse_planner_question(question), (task, index, last))
                last = answer
        for last in ("18 Wh.", "-"):
            self.assertEqual(parse_planner_question(planner_question("Weg 3 m plus 4 m", 2, last)),
                             ("Weg 3 m plus 4 m", 2, last))
        for broken in ("Frage: x | Schritt 1, zuletzt: -", "Aufgabe: x | Schritt a, zuletzt: -",
                       "Aufgabe: x | Schritt 1", "Aufgabe: x, zuletzt: -"):
            with self.assertRaises(ValueError):
                parse_planner_question(broken)

    def test_runs_end_complete(self):
        rule = PlanConstraint("Buchstaben in Forschung > mal 4", "-")
        out = b"Sprache: Wie viele Buchstaben hat das Wort Forschun"
        self.assertFalse(rule.allows(out, ord("4")))  # "Forschun4"
        self.assertFalse(rule.allows(out, ord("?")))
        self.assertTrue(rule.allows(out, ord("g")))
        self.assertTrue(rule.allows(out + b"g", ord("?")))

    def test_numbers_come_from_task_or_last(self):
        task = "7 plus 12 > Python das % 4"
        self.assertTrue(self.valid(task, "-", "Mathematik: Was ist 7+12?"))
        self.assertFalse(self.valid(task, "-", "Mathematik: Was ist 7+13?"))
        self.assertFalse(self.valid(task, "-", "Mathematik: Was ist 7+1?"))  # only a prefix of 12
        self.assertTrue(self.valid(task, "19", "Programmierung: Was liefert Python 19 % 4?"))
        self.assertFalse(self.valid(task, "-", "Programmierung: Was liefert Python 19 % 4?"))

    def test_result_copies_last_exactly(self):
        self.assertTrue(self.valid("Leistung 3 W 6 h", "18 Wh.", "Ergebnis: 18 Wh."))
        self.assertFalse(self.valid("Leistung 3 W 6 h", "18 Wh.", "Ergebnis: 18"))
        self.assertFalse(self.valid("Leistung 3 W 6 h", "18 Wh.", "Ergebnis: 18 Wh.x"))

    def test_head_is_a_subject_or_the_result(self):
        rule = PlanConstraint("Buchstaben in Sonne", "-")
        self.assertFalse(rule.valid("Kochen: Suppe"))
        self.assertFalse(rule.valid("Physik: "))  # nothing asked before EOS
        self.assertFalse(rule.valid(""))
        for out in (b"", b"Sprache: Wie", b"Ergebnis: ", b"Ergebnis: -"):
            self.assertFalse(rule.allows(out, BOS))
            self.assertFalse(rule.allows(out, PAD))


@unittest.skipUnless(TORCH, "torch is needed")
class RepairTests(unittest.TestCase):
    """R12: the repair loop on scripted and on tiny random models."""

    TASK = "Buchstaben in Forschung > mal 4"

    def scripted(self, want, second=None):
        asked = plan_prompt(self.TASK, 1, "-")
        return ScriptedNet({asked: (want, second)}), [BOS, *asked.encode()]

    def test_valid_plan_is_returned_unchanged(self):
        net, tokens = self.scripted("Sprache: Wie viele Buchstaben hat das Wort Forschung?")
        raw = net.generate(tokens, 96)
        out = constrained_generate(net, tokens, 96, PlanConstraint(self.TASK, "-"))
        self.assertEqual(out, raw)
        self.assertEqual((net.forwards, net.generates), (0, 2))

    def test_first_forbidden_byte_is_repaired(self):
        right = "Sprache: Wie viele Buchstaben hat das Wort Forschung?"
        net, tokens = self.scripted("Sprache: Wie viele Buchstaben hat das Wort Forschun4?", right)
        out = constrained_generate(net, tokens, 96, PlanConstraint(self.TASK, "-"))
        self.assertEqual(out, [*right.encode(), EOS])
        self.assertEqual((net.forwards, net.generates), (1, 2))

    def test_repair_at_the_context_end(self):
        asked = plan_prompt(self.TASK, 1, "-")
        tokens = [BOS, *asked.encode()]
        room = 256 - len(tokens)
        allowed = "Sprache: " + " " * (room - len("Sprache: Wie")) + "Wie"
        net = ScriptedNet({asked: (allowed + "x", allowed + " ")})  # "Wiex": no word
        out = constrained_generate(net, tokens, room + 1, PlanConstraint(self.TASK, "-"))
        self.assertEqual(len(out), room + 1)
        self.assertEqual(bytes(out), (allowed + " ").encode())
        self.assertEqual((net.forwards, net.generates), (1, 1))

    def test_repair_loop_equals_masked_decoding_on_tiny_models(self):
        from ugin.modelconfig import ModelConfig
        from ugin.modelcore import Model

        task = "Buchstaben in Fenster > mal 3 > Python das % 4"
        asked = plan_prompt(task, 2, "7")
        tokens, rule = [BOS, *asked.encode()], PlanConstraint(task, "7")
        repaired = 0
        for seed in range(8):
            torch.manual_seed(seed)
            net = Model(ModelConfig(context=256, width=32, layers=2, heads=4)).eval()
            with torch.no_grad():
                for parameter in net.parameters():
                    parameter.mul_(8)  # sharper logits: no near-ties between the two paths
            raw = net.generate(tokens, 40)
            out = constrained_generate(net, tokens, 40, rule, raw=raw)
            self.assertEqual(out, masked_generate(net, tokens, 40, rule), seed)
            repaired += out != raw
            if out[-1:] == [EOS]:
                self.assertTrue(rule.valid(bytes(out[:-1]).decode()))
        self.assertGreater(repaired, 0)


class ChainReportTests(unittest.TestCase):
    """R12 in check: raw numbers unchanged, constrained ones beside them."""

    @classmethod
    def setUpClass(cls):
        cls.held = held_chains()

    def test_raw_numbers_are_unchanged(self):
        core_table, expert_tables = tables(self.held)
        experts = {subject: TableNet(expert_tables[subject]) for subject in ORDER}
        for count in (10, None):
            new = _chain_report(self.held, TableNet(core_table), experts, count, False)
            old = old_check_loop(self.held, TableNet(core_table), experts, count)
            self.assertEqual(new, old)
            self.assertEqual(json.dumps(new), json.dumps(old))
            self.assertNotIn("constrained", new)

    def test_check_takes_the_split(self):
        core_table, expert_tables = tables(self.held)
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder).resolve()
            nets = {home: TableNet(core_table)}
            sealed = checked(home, nets, count=None, split="sealed")
            self.assertEqual(sealed["split"], "sealed")
            self.assertEqual(sum(sum(found.values()) for found in sealed["first_failure"].values()),
                             2 * 436)
            self.assertNotIn("split", checked(home, nets, count=1))
            with self.assertRaises(ValueError):
                checked(home, nets, split="train")

    def test_check_reports_r12_by_default(self):
        """The R12 gate passed on both splits (24.11.2026): on by default."""
        import inspect

        from ugin import verbund

        self.assertIs(inspect.signature(verbund.check).parameters["constrained"].default, True)

    @unittest.skipUnless(TORCH, "torch is needed")
    def test_constrained_never_loses_a_right_chain(self):
        texts, expert_tables = {}, {subject: {} for subject in ORDER}
        for n, (_, task, steps) in enumerate(self.held):
            for i, (question, answer) in enumerate(planning_rows(task, steps)):
                asked = prompt(f"[{PLANNING}] {question}", PLANNING)
                subject, _, rest = answer.partition(": ")
                if subject == "Sprache":  # a word it did not copy: the rule repairs it
                    texts[asked] = (answer[:-2] + "4?", answer)
                elif (n + i) % 17 == 0 and subject in ORDER:  # a wrong subject: allowed, stays wrong
                    texts[asked] = (f"{ORDER[ORDER.index(subject) - 1]}: {rest}", None)
                else:
                    texts[asked] = (answer, None)
            for i, (subject, question, answer) in enumerate(steps):
                key = prompt(f"[{subject}] {question}", subject)
                texts[key] = (answer if (n + i) % 5 else "0", None)
                # Few Logik questions recur in many chains: those stay right.
                expert_tables[subject].setdefault(
                    key, answer if (n * 3 + i) % 19 or subject == "Logik" else "1")
        core = ScriptedNet(texts)
        experts = {subject: TableNet(table) for subject, table in expert_tables.items()}
        memo: dict = {}
        raw = chain_outcomes(self.held, core, experts, None, memo=memo)
        fixed = chain_outcomes(self.held, core, experts, None, constrained=True, memo=memo)
        right = {(family, setup) for family, setup, where in raw["chains"] if where is None}
        now = {(family, setup) for family, setup, where in fixed["chains"] if where is None}
        self.assertTrue(right)
        self.assertLessEqual(right, now)
        self.assertGreater(len(now), len(right))
        for length, setups in raw["per_length"].items():
            for setup, (count, total) in setups.items():
                self.assertGreaterEqual(fixed["per_length"][length][setup][0], count)
        self.assertGreaterEqual(fixed["repaired_turns"], 1)
        self.assertEqual(raw["repaired_turns"], 0)
        # Each repaired plan is repaired once per check, however often it is asked.
        self.assertEqual(core.forwards, sum(1 for key, out in memo.items()
                                            if key[-1] == "R12" and out != memo[key[:-1]]))
        # Memo and early stop give what the whole chains give under the rule.
        reference = []
        for length in range(2, len(ORDER) + 1):
            for setup, used in (("Kern allein", {}), ("Kern + Experten", experts)):
                for family, task, steps in (c for c in self.held if len(c[2]) == length):
                    def ask(domain, question):
                        return _answer(used.get(domain, core), domain, question, {}, True,
                                       {"repaired_turns": 0})

                    reference.append((family, setup, failed_at(*run(task, ask), steps)))
        self.assertEqual(fixed["chains"], reference)
        # The goal counts the raw chains, even when the rule makes more come out right.
        report = _chain_report(self.held, core, experts, 10, True)
        self.assertFalse(report["goal_three_six_subject_chains"])
        self.assertEqual(report["per_length"][6]["Kern + Experten"][0], 0)
        self.assertGreaterEqual(report["constrained"]["per_length"][6]["Kern + Experten"][0], 3)
        self.assertEqual(list(report), ["experts", "per_length", "first_failure",
                                        "goal_three_six_subject_chains", "constrained"])

    def test_r13_practice_rows_pass_the_constraint(self):
        from ugin import studydata

        if not hasattr(studydata, "_practice_rows"):
            self.skipTest("R13 is not built")
        practice = studydata._practice_rows("r13")
        self.assertTrue(practice)
        for family, question, answer in practice:
            task, _, last = parse_planner_question(question)
            self.assertTrue(PlanConstraint(task, last).valid(answer), (family, answer))


class ChatTests(unittest.TestCase):
    """R12 never reaches chat: its answers are never restricted."""

    HIDDEN = {"constrained_generate", "PlanConstraint", "template_words", "chain_outcomes",
              "_chain_report", "_answer"}

    def test_constrained_decoding_is_unreachable_from_chat(self):
        root = Path(verbund.__file__).parent
        for path in sorted(root.rglob("*.py")):
            if path == root / "verbund.py":
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("verbund"):
                    self.assertFalse({alias.name for alias in node.names} & self.HIDDEN, path)
                if isinstance(node, ast.Import):
                    self.assertFalse(any(alias.name.endswith("verbund") for alias in node.names), path)
                self.assertNotIn(getattr(node, "id", None), self.HIDDEN, path)
                self.assertNotIn(getattr(node, "attr", None), self.HIDDEN, path)
        source = (root / "chat.py").read_text(encoding="utf-8")
        self.assertNotIn("constrained", source)
        imported = {alias.name for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("verbund")
                    for alias in node.names}
        self.assertLessEqual(imported, {"PLANNING", "run"})

        def arguments(name, cls, function):
            tree = ast.parse((root / name).read_text(encoding="utf-8"))
            body = next(n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls) \
                if cls else tree.body
            found = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == function)
            return [a.arg for a in found.args.args]

        self.assertEqual(arguments("verbund.py", None, "run"), ["task", "ask", "max_steps"])
        self.assertEqual(arguments("modelcore.py", "Model", "generate"), ["self", "tokens", "max_new"])
        self.assertEqual(arguments("graphmodel.py", "GraphModel", "generate"),
                         ["self", "tokens", "max_new"])

    def test_chat_chain_keeps_the_raw_plan(self):
        from ugin.chat import Chat

        wrong = "Sprache: Wie viele Buchstaben hat das Wort Forschun4?"
        asked = []

        def generate(text, max_new=96, domain=None):
            question = text.rsplit(f"[{domain}] ", 1)[1].rsplit("\nUGIN:", 1)[0]
            asked.append((domain, question))
            if domain == PLANNING:
                return ("Ergebnis: 9" if "Schritt 2" in question else wrong), None
            return "9", None

        runtime = SimpleNamespace(
            configured=True, generate=generate,
            descriptor=lambda domain=None: ({"config": {"context": 256}}, None))
        answer = Chat.verbund(SimpleNamespace(model_runtime=runtime), "Buchstaben in Forschung > mal 4")
        self.assertIn("Forschun4", answer)
        self.assertIn(("Sprache", "Wie viele Buchstaben hat das Wort Forschun4?"), asked)
        self.assertIn("Ergebnis des Kerns: 9", answer)


if __name__ == "__main__":
    unittest.main()

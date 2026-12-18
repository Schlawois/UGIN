"""Decision 17: the newest accepted model is offered to the chat through the
owner's registry, per subject where it is not worse."""

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import roundmemo

from ugin import learningplan

PROJECT = Path(__file__).resolve().parents[1]
TINY = {"width": 16, "layers": 1, "heads": 2, "context": 192, "expansion": 3,
        "checkpoint_blocks": False}
TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(sys.platform == "linux", "Linux learning supervisor")
class TakeoverRulesTests(unittest.TestCase):
    """takeover() with a stubbed registry: which comparison takes which path."""

    def setUp(self):
        roundmemo.enable(self)
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        (root / "config.json").write_text(json.dumps(TINY))
        self.home, self.state = root / "learning", root / "state"
        learningplan.initialize(self.home, rounds=1, config=root / "config.json")
        (self.state / "text-checkpoints").mkdir(parents=True)
        (self.state / "text-checkpoints" / "old.npz").write_bytes(b"old chat model")
        learningplan.write(self.state / "text-checkpoints" / "current.json", {"file": "old.npz"})
        for name in ("candidate.pt", "bundle.npz", "data.sqlite", "initial.npz"):
            (root / name).write_bytes(name.encode())
        self.offer = tuple(root / name for name in
                           ("candidate.pt", "bundle.npz", "data.sqlite", "initial.npz"))

    def tearDown(self):
        self.temp.cleanup()

    def takeover(self, registry, offer=None, seen=None):
        """``offer(home)`` and ``seen`` (bundle name -> sorted family hashes)
        stand in for the accepted rounds and their lineages."""
        from types import SimpleNamespace

        with (
            mock.patch.object(learningplan, "_candidate",
                              side_effect=offer or (lambda home: self.offer)),
            mock.patch("ugin.modeldeploy.Registry", return_value=registry),
            mock.patch("ugin.modelbundle.bundle_lineage", side_effect=lambda path: path.name),
            mock.patch("ugin.lineage.parse",
                       side_effect=lambda name: (0, (seen or {}).get(name, []), True)),
            mock.patch("ugin.textbrain.TextBrain.decode",
                       return_value=SimpleNamespace(arch=SimpleNamespace(context=128))),
        ):
            return learningplan.takeover(self.home, self.state)

    def registry(self, champions, assess):
        domains = {name: {"exact": 0, "examples": 16, "nll": 1.0}
                   for name in learningplan.GATE_DOMAINS}
        registry = mock.Mock()
        registry.root = Path(self.temp.name) / "registry"
        registry.active.return_value = None
        registry.subjects.return_value = champions
        registry.assess.side_effect = assess or (lambda *a, **k: {
            "review": "r" * 32, "passed": True, "baseline_kind": "bundle",
            "baseline": {"domains": domains}, "candidate": {"domains": domains}})
        registry.activate.return_value = {"subjects": ["Logik"]}
        return registry

    def test_against_a_subject_model_only_its_subjects_change_hands(self):
        champion = {"Logik": {"bundle_sha256": "c" * 64, "candidate_sha256": "x"}}
        registry = self.registry(champion, None)
        result = self.takeover(registry)
        # Old model for five subjects, the subject model for Logik: two comparisons.
        self.assertEqual([call.kwargs["champion"] for call in registry.assess.call_args_list],
                         [None, "c" * 64])
        self.assertEqual([call.kwargs["subjects"] for call in registry.activate.call_args_list],
                         [False, True])  # a whole pass against the subject model too
        self.assertEqual(result["offers"]["Kern"][1]["activated_subjects"], ["Logik"])
        used = learningplan.read(self.home / "takeover-families.json")
        self.assertGreaterEqual(len(used), 12)

    def test_an_expert_is_offered_only_for_its_own_subject(self):
        (self.home / "experts" / "Logik").mkdir(parents=True)
        (self.home / "experts" / "Logik" / "plan.sha256").write_text("x")
        registry = self.registry({}, None)
        result = self.takeover(registry)
        self.assertEqual([call.kwargs["subjects"] for call in registry.activate.call_args_list],
                         [False, ["Logik"]])  # the core as a whole, the expert its subject
        self.assertEqual(sorted(result["offers"]), ["Kern", "Logik"])

    def test_an_expert_that_has_seen_its_whole_subject_is_not_offered(self):
        from ugin.lineage import family_hash
        from ugin.studydata import rows

        (self.home / "experts" / "Logik").mkdir(parents=True)
        (self.home / "experts" / "Logik" / "plan.sha256").write_text("x")
        expert = (self.offer[0], self.offer[1].with_name("expert.npz"), *self.offer[2:])
        everything = sorted({family_hash(r["family"]) for level in range(9) for r in rows(level)})
        registry = self.registry({}, None)
        result = self.takeover(registry, lambda home: expert if home.name == "Logik" else self.offer,
                               {"expert.npz": everything})
        # No audit can judge it; the core is still judged, on tasks it never saw.
        self.assertEqual(result["offers"]["Logik"],
                         [{"skipped": "every task of its subject was in its training data"}])
        self.assertEqual([call.kwargs["champion"] for call in registry.assess.call_args_list], [None])
        self.assertGreaterEqual(len(learningplan.read(self.home / "takeover-families.json")), 12)

    def test_what_a_subject_model_saw_stays_out_when_its_expert_is_skipped(self):
        from ugin.lineage import family_hash
        from ugin.studydata import rows

        (self.home / "experts" / "Logik").mkdir(parents=True)
        (self.home / "experts" / "Logik" / "plan.sha256").write_text("x")
        expert = (self.offer[0], self.offer[1].with_name("expert.npz"), *self.offer[2:])
        everything = sorted({family_hash(r["family"]) for level in range(9) for r in rows(level)})
        # The expert's older round answers Logik today and has seen part of it.
        older = sorted({family_hash(r["family"]) for r in rows(6) if r["domain"] == "Logik"})
        registry = self.registry({"Logik": {"bundle_sha256": "c" * 64, "candidate_sha256": "x"}}, None)
        result = self.takeover(registry, lambda home: expert if home.name == "Logik" else self.offer,
                               {"expert.npz": everything, "c" * 64 + ".npz": older})
        self.assertIn("skipped", result["offers"]["Logik"][0])
        audit = Path(registry.assess.call_args.args[2]).with_suffix(".jsonl")
        families = {json.loads(line)["family"] for line in audit.read_text().splitlines()}
        self.assertTrue(families)
        self.assertFalse({family_hash(f) for f in families} & set(older))

    def test_audit_tasks_stay_fresh_when_nothing_was_assessed(self):
        def failing(*args, **kwargs):
            raise RuntimeError("sandbox unavailable")

        result = self.takeover(self.registry({}, failing))
        self.assertEqual(result["offers"]["Kern"], [{"error": "sandbox unavailable"}])
        self.assertFalse((self.home / "takeover-families.json").exists())


@unittest.skipUnless(sys.platform == "linux" and TORCH, "Integrated Linux supervisor")
class TakeoverTests(unittest.TestCase):
    def setUp(self):
        roundmemo.enable(self)

    def test_takeover_audits_undisclosed_tasks_and_follows_the_registry(self):
        from ugin.app import App
        from ugin.lineage import ensure_unseen
        from ugin.modelbundle import bundle_lineage
        from ugin.modeldeploy import Registry

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / "state"
            config_dir = state_dir / "demo-config"
            config_dir.mkdir(parents=True)
            for name in ("core.json", "policy.json"):
                shutil.copyfile(PROJECT / "config" / name, config_dir / name)
            App(state_dir, config=config_dir).close()  # stores the old chat model
            (root / "config.json").write_text(json.dumps(TINY))
            home = root / "learning"
            learningplan.initialize(home, rounds=1, steps=20, config=root / "config.json",
                                    strategy_mode="adaptive")
            with self.assertRaises(ValueError):  # nothing accepted yet
                learningplan.takeover(home, state_dir)
            learningplan.command(home, "run")
            done = learningplan.run(home, max_seconds=600)
            self.assertTrue(done["rounds"][0]["accepted"])
            result = learningplan.takeover(home, state_dir)
            comparison, = result["offers"]["Kern"]
            self.assertEqual(comparison["against"], "legacy")
            # The six subjects and the core's subject recognition (planning
            # tasks are mostly too long for the old chat model's context).
            self.assertLessEqual({*learningplan.GATE_DOMAINS, "Fachwahl"}, set(comparison["subjects"]))
            self.assertLessEqual(set(comparison["subjects"]),
                                 {*learningplan.GATE_DOMAINS, "Fachwahl", "Planung"})
            registry = Registry(config_dir / "runtime")
            self.assertEqual(result["chat_now"]["whole_model"], bool(registry.active()))
            self.assertEqual(sorted(result["chat_now"]["subjects"]), sorted(registry.subjects()))
            self.assertEqual(set(result["chat_now"]["subjects"].values()) - {"Kern"}, set())
            self.assertEqual(sorted(comparison["activated_subjects"]),
                             sorted(registry.subjects()) or
                             (sorted(comparison["subjects"]) if registry.active() else []))
            # The audit tasks were never disclosed to the model and are never reused.
            used = set(learningplan.read(home / "takeover-families.json"))
            self.assertGreaterEqual(len(used), 12)
            ensure_unseen(bundle_lineage(home / done["rounds"][0]["bundle"]), used)
            again = learningplan.takeover(home, state_dir)
            self.assertNotEqual(again["audit"], result["audit"])
            later = set(learningplan.read(home / "takeover-families.json"))
            self.assertGreaterEqual(len(later - used), 12)


class VerbundTests(unittest.TestCase):
    """Tasks for several experts: the core plans, experts answer in turn."""

    def setUp(self):
        from ugin import verbund
        from ugin.studydata import curriculum_chains

        self.verbund = verbund
        self.chains = curriculum_chains()

    def perfect(self):
        """A core and experts that answer every planning and step question right."""
        known = {}
        for _, task, steps in self.chains:
            known.update((("Planung", q), a) for q, a in self.verbund.planning_rows(task, steps))
            known.update(((subject, q), a) for subject, q, a in steps)
        return lambda domain, question: known.get((domain, question), "")

    def test_chains_reach_from_two_subjects_to_all_six(self):
        from collections import Counter

        from ugin.studydata import _chains, planning_audit

        lengths = Counter(len(steps) for _, _, steps in _chains())
        self.assertEqual(lengths, dict.fromkeys(range(2, 7), 400))
        # Held back for the takeover audit: validation chains no curriculum data contains.
        audit = {r["family"] for r in planning_audit()}
        self.assertEqual(len(self.chains) + len(audit), 2000)
        self.assertTrue(audit)
        self.assertFalse(audit & {name for name, _, _ in self.chains})
        six = [steps for _, _, steps in self.chains if len(steps) == 6]
        self.assertTrue(all([s for s, _, _ in steps] == list(self.verbund.ORDER) for steps in six))
        for _, task, steps in self.chains:  # Logik only right after Forschung or first
            subjects = [s for s, _, _ in steps]
            if "Logik" in subjects[1:]:
                self.assertEqual(subjects[subjects.index("Logik") - 1], "Forschung")
        self.assertEqual(len({task for _, task, _ in self.chains}), len(self.chains))
        from ugin.modeldata import split_for
        from ugin.studydata import curriculum_chains, rows

        self.assertEqual(self.chains, curriculum_chains())
        self.assertEqual({split_for(family) for family in audit}, {"validation"})
        # Every step asks a question its subject's curriculum trains: the expert has
        # learned it, and no planning row shows a held-out question with its answer.
        known = {r["question"] for r in rows(8, extras=False) if split_for(r["family"]) == "train"}
        self.assertLessEqual({f"[{s}] {q}" for _, _, steps in _chains() for s, q, _ in steps}, known)
        # A review takes the first row of a family: these cover every kind of step.
        data = rows(0, context=256)
        self.assertFalse(audit & {r["family"] for r in data})
        first: dict = {}
        for row in (r for r in data if r["domain"] == "Planung"):
            first.setdefault(row["family"], row)
        # A few rows of each of many chains: variety for copying.
        self.assertLessEqual(max(Counter(r["family"] for r in data if r["domain"] == "Planung")
                                 .values()), 3)
        kinds = Counter("Ergebnis" if r["answer"].startswith("Ergebnis") else
                        "erster" if "Schritt 1," in r["question"] else "später"
                        for r in first.values())
        self.assertGreater(min(kinds[k] for k in ("Ergebnis", "erster", "später")), 100)

    def test_copy_practice_shows_made_up_words_and_only_in_train(self):
        from ugin.modeldata import split_for
        from ugin.studydata import (
            PRACTICE_CHAINS,
            WORDS,
            _chains,
            _known,
            _practice,
            rows,
        )

        practice = _practice()
        self.assertEqual(len(practice), PRACTICE_CHAINS)
        self.assertEqual({split_for(family) for family, _, _ in practice}, {"train"})
        self.assertTrue(all("Schritt 1," in question for _, question, _ in practice))
        # Never a row of a curriculum or audit chain: nothing held out leaks.
        tasks = {question.split(" | ")[0].removeprefix("Aufgabe: ") for _, question, _ in practice}
        self.assertFalse(tasks & {task for _, task, _ in _chains()})
        for _, _, answer in practice:  # nor a held-out question as a row's text
            subject, question = answer.split(": ", 1)
            self.assertTrue(subject == "Sprache" or f"[{subject}] {question}" in _known(), answer)
        words = [answer.rsplit(" ", 1)[1][:-1] for _, _, answer in practice
                 if answer.startswith("Sprache: ")]
        self.assertGreater(len(set(words)), len(practice) // 2)
        self.assertFalse(set(words) & set(WORDS))  # copied, never recalled
        self.assertLessEqual({family for family, _, _ in practice},
                             {r["family"] for r in rows(0, context=256)})

    def test_harder_chains_repeat_number_subjects_new_chains_only_train(self):
        from ugin.modeldata import split_for
        from ugin.studydata import _chains, _harder, _new_chains, _practice, rows

        harder = _harder()
        self.assertEqual({len(steps) for _, _, steps in harder}, {7, 8})
        for _, _, steps in harder:
            subjects = [subject for subject, _, _ in steps]
            self.assertNotIn("Sprache", subjects[1:])
            self.assertLess(len(set(subjects)), len(subjects))  # a subject repeats
            if "Logik" in subjects:
                self.assertEqual(subjects[-2:], ["Forschung", "Logik"])
        self.assertEqual({split_for(f) for f, _, _ in harder}, {"train", "validation", "sealed"})
        first, second = _new_chains(1, 0), _new_chains(2, 1)  # stage 1: its own lengths too
        self.assertGreater(min(len(first), len(second)), 350)
        self.assertEqual({len(s) for _, _, s in first}, {2, 3, 4, 5, 6})
        self.assertEqual({len(s) for _, _, s in second}, {2, 3, 4, 5, 6, 7, 8})
        self.assertEqual({split_for(f) for f, _, _ in first + second}, {"train"})
        practice = {q.split(" | ")[0].removeprefix("Aufgabe: ") for _, q, _ in _practice()}
        for new in (first, second):
            tasks = [task for _, task, _ in new]
            self.assertEqual(len(set(tasks)), len(tasks))
            self.assertFalse(set(tasks) & ({t for _, t, _ in (*_chains(), *harder)} | practice))
        staged = {r["family"] for r in rows(0, context=256, planning=(1, 2))}
        self.assertLessEqual({f for f, _, _ in (*harder, *second)}, staged)
        self.assertFalse(staged & {f for f, _, _ in first})  # a new set replaces the last one
        self.assertFalse({r["family"] for r in rows(0, context=256)} & {f for f, _, _ in first})

    def test_an_eight_step_chain_runs_to_its_result(self):
        from ugin.studydata import _harder

        _, task, steps = next(c for c in _harder() if len(c[2]) == 8)
        answers = {("Planung", q): a for q, a in self.verbund.planning_rows(task, steps)}
        answers.update(((subject, q), a) for subject, q, a in steps)
        done, result = self.verbund.run(task, lambda domain, question: answers[(domain, question)])
        self.assertEqual((done, result), (steps, steps[-1][2]))

    def test_a_failed_chain_names_where_it_went_wrong(self):
        failed_at = self.verbund.failed_at
        steps = [("Mathematik", "Was ist 3*2?", "6"),
                 ("Physik", "Leistung 6 W, Zeit 2 h. Energie?", "12 Wh.")]
        self.assertIsNone(failed_at(steps, "12 Wh.", steps))
        wrong = [steps[0], ("Physik", steps[1][1], "13 Wh.")]
        self.assertEqual(failed_at(wrong, "13 Wh.", steps), "Physik")  # the expert's answer
        self.assertEqual(failed_at([("Mathematik", "Was ist 3*3?", "9")], None, steps), "Planung")
        self.assertEqual(failed_at(steps[:1], "6", steps), "Planung")  # ended too early
        self.assertEqual(failed_at(steps, "12", steps), "Planung")  # a wrong result line

    def test_the_core_and_the_experts_take_turns_until_the_result(self):
        name, task, steps = next(c for c in self.chains if len(c[2]) == 6)
        perfect = self.perfect()
        asked = []

        def ask(domain, question):
            asked.append(domain)
            return perfect(domain, question)

        done, result = self.verbund.run(task, ask)
        self.assertEqual(result, steps[-1][2])
        self.assertEqual(done, steps)
        expected = [d for subject in self.verbund.ORDER for d in ("Planung", subject)] + ["Planung"]
        self.assertEqual(asked, expected)  # Kern > Fach > Kern > Fach > ... > Kern
        # A planner that names no known subject stops the chain.
        self.assertEqual(self.verbund.run(task, lambda d, q: "Kochen: Suppe")[1], None)

    def test_the_core_decides_on_a_chain_and_the_command_forces_one(self):
        from types import SimpleNamespace
        from unittest import mock

        from ugin.chat import Chat

        runtime = SimpleNamespace(configured=True, routes=lambda: False, serves=lambda d: True)
        chat = SimpleNamespace(model_runtime=runtime, learner=SimpleNamespace(
            brain=SimpleNamespace(corpus=SimpleNamespace(examples=[]))))
        chat.core_subject = lambda question: None  # the core's own recognition not trusted yet
        chat.verbund = mock.Mock(return_value="Kette")
        task = "Buchstaben in Sommer > mal 3 > Python das % 4"
        self.assertEqual(Chat.neural(chat, task), "Kette")  # decided: several experts
        chat.verbund.assert_called_once_with(task, forced=False)
        # A plan that fails is answered as usual, by a subject's model.
        chat.verbund = mock.Mock(return_value=None)
        with self.assertRaises(AttributeError):  # on to the (absent) subject models
            Chat.neural(chat, task)
        chat.verbund.assert_called_once_with(task, forced=False)
        chat.verbund = mock.Mock(return_value="Kette")
        chat.core_subject = lambda question: "Planung"  # the core itself says so
        self.assertEqual(Chat.neural(chat, "irgendeine Aufgabe"), "Kette")
        runtime.serves = lambda d: d != "Planung"  # no model plans: no chain
        chat.verbund.reset_mock()
        with self.assertRaises(AttributeError):
            Chat.neural(chat, "irgendeine Aufgabe")
        chat.verbund.assert_not_called()
        runtime.serves = lambda d: True
        chat.verbund.reset_mock()
        with self.assertRaises(AttributeError):  # no chain: on to the (absent) models
            chat.core_subject = lambda question: None
            Chat.neural(chat, "Was ist 3+4?")
        chat.verbund.assert_not_called()

    def test_the_chat_command_runs_a_chain_with_the_registered_models(self):
        from types import SimpleNamespace

        from ugin.chat import Chat

        name, task, steps = next(c for c in self.chains if len(c[2]) == 3)
        perfect = self.perfect()
        runtime = SimpleNamespace(
            configured=True,
            descriptor=lambda domain=None: ({"config": {"context": 256}}, None),
            generate=lambda prompt, max_new=96, domain=None: (
                perfect(domain, prompt.rsplit(f"[{domain}] ", 1)[1].rsplit("\nUGIN:", 1)[0]),
                None))
        chat = SimpleNamespace(model_runtime=runtime)
        answer = Chat.verbund(chat, task)
        self.assertIn(f"Ergebnis des Kerns: {steps[-1][2]}", answer)
        self.assertIn(f"1. Kern → {steps[0][0]}: {steps[0][1]} → {steps[0][2]}", answer)


class RoutingTests(unittest.TestCase):
    """The core hands a question to the expert of its subject."""

    def test_the_core_learns_the_subject_of_its_own_questions(self):
        from collections import Counter

        from ugin.modeldata import ROUTING, ROUTING_QUESTION, split_for
        from ugin.studydata import ROUTE_PER_SUBJECT, rows

        values = rows(2)
        from ugin.studydata import curriculum_chains

        source = {(r["question"].split("] ", 1)[1], r["family"]): r["domain"]
                  for r in rows(8) if r["domain"] != ROUTING}  # questions of all levels
        source.update(((task, family), "Planung") for family, task, _ in curriculum_chains())
        routed = [r for r in values if r["domain"] == ROUTING]
        # The six subjects and "Planung": a task that needs several experts.
        self.assertEqual(Counter(r["answer"] for r in routed),
                         dict.fromkeys([*learningplan.GATE_DOMAINS, "Planung"], ROUTE_PER_SUBJECT))
        prefix = len(f"[{ROUTING}] " + ROUTING_QUESTION.format(""))
        for row in routed:  # in the split of the question it quotes
            family = row["family"].removeprefix("route:")
            self.assertEqual(source[(row["question"][prefix:], family)], row["answer"])
            self.assertEqual(split_for(row["family"]), split_for(family))
        self.assertEqual({split_for(r["family"]) for r in routed}, {"train", "validation", "sealed"})
        from ugin.studydata import routing_audit

        held = routing_audit()  # held back for the chat takeover's audit
        self.assertTrue(held)
        self.assertFalse({r["family"] for r in held} & {r["family"] for r in rows(8)})
        self.assertEqual({split_for(r["family"]) for r in held}, {"validation"})
        here = {r["family"] for r in values if r["domain"] != ROUTING}
        # Also questions of higher levels, which the core cannot solve yet.
        self.assertTrue([r for r in routed if r["family"].removeprefix("route:") not in here])
        self.assertEqual(values, rows(2))  # fixed sample

    def test_questions_reach_their_subject_also_without_technical_terms(self):
        from types import SimpleNamespace

        from ugin.domains import route_question

        corpus = SimpleNamespace(examples=[])
        for question, subject in (
            ("Buchstaben in Sommer > mal 3 > Python das % 4", "Planung"),  # a chain
            ("3 plus 4 > Python das % 5", "Planung"),
            ("Was ist 3+4?", "Mathematik"), ("Löse x+5=9.", "Mathematik"),
            ("Leistung 20 W, Zeit 2 h. Energie?", "Physik"),
            ("Was liefert Python 2 + 3?", "Programmierung"),
            ("Wie lautet der Plural von Hund?", "Sprache"),
            ("Werte aus: wahr und falsch.", "Logik"),
            ("Pruefe die Hypothese konstanter Differenz fuer [2, 4, 6].", "Forschung"),
        ):
            self.assertEqual(route_question(corpus, question)["domain"], subject, question)
        # A subject only the corpus knows (an owner-added one) is still reached.
        corpus.examples = [SimpleNamespace(split="train", domain="Chemie",
                                           question=f"Welche Ordnungszahl hat Element {n}?")
                           for n in range(30)]
        self.assertEqual(route_question(corpus, "Ordnungszahl von Element 5?")["domain"], "Chemie")


@unittest.skipUnless(sys.platform == "linux", "Linux learning supervisor")
class FollowCoreTests(unittest.TestCase):
    """Stubbed review: an expert continues from the core only when that is
    better in its subject, and each core model is compared once."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        (root / "config.json").write_text(json.dumps(TINY))
        self.home, self.expert = root / "learning", root / "learning" / "experts" / "Logik"
        learningplan.initialize(self.home, rounds=1, config=root / "config.json")
        (self.home / "experts").mkdir()
        learningplan.initialize(self.expert, rounds=1, config=root / "config.json",
                                subject="Logik")
        self.states = []
        for home in (self.home, self.expert):
            bundle = home / "rounds" / "r" / "review-x" / "model.npz"
            bundle.parent.mkdir(parents=True)
            bundle.write_bytes(home.name.encode())
            state = learningplan.read(home / "state.json")
            state["rounds"].append({"bundle": str(bundle.relative_to(home)), "accepted": True})
            learningplan.write(home / "state.json", state)
            self.states.append(state)

    def tearDown(self):
        self.temp.cleanup()

    def follow(self, core_score, own_score):
        calls = []

        def task(name, args, *rest, **kwargs):
            args = [str(a) for a in args]
            calls.append(name)
            self.assertEqual(kwargs["sandbox_ro"], [self.home / "rounds" / "r" / "review-x"])
            side = {"nll": 1.0, "exact": 0, "examples": 48, "domains": {
                "Logik": {"exact": 0, "examples": 48, "nll": 1.0}}}
            strata = {name: {"validation": {"domains": {"Logik": {
                "examples": 48, "exact": score, "reachable": 48, "reachable_exact": score}}}}
                for name, score in (("strata", core_score), ("baseline_strata", own_score))}
            learningplan.write(Path(args[args.index("--output") + 1]),
                               {"candidate": side, "baseline": side} | strata)

        with mock.patch.object(learningplan, "bounded_task", side_effect=task):
            learningplan.follow_core(self.home, self.states[0], learningplan.plan_at(self.home),
                                     self.expert, self.states[1], 60)
        return calls, learningplan.plan_at(self.expert)

    def test_the_weakest_subject_trains_next_and_every_third_round_goes_by_turns(self):
        subjects = learningplan.GATE_DOMAINS

        def report(home, solved):
            learningplan.write(home / "report.json", {"strata": {"validation": {"domains": {
                name: {"reachable": 16, "reachable_exact": k} for name, k in solved.items()}}}})
            return {"report": "report.json", "accepted": True}

        state = self.states[0]
        state["rounds"] = [report(self.home, dict.fromkeys(subjects, 8) | {"Sprache": 2})]
        expert = learningplan.read(self.expert / "state.json") | {"rounds": []}
        learningplan.write(self.expert / "state.json", expert)  # no expert review yet
        self.assertEqual(learningplan.expert_subject(self.home, state), "Sprache")
        state["expert_last"] = "Sprache"  # never the same subject twice in a row
        self.assertEqual(learningplan.expert_subject(self.home, state), subjects[0])
        # An expert's own review counts for its subject: Logik's expert is the weakest.
        expert["rounds"] = [report(self.expert, {"Logik": 1})]
        learningplan.write(self.expert / "state.json", expert)
        self.assertEqual(learningplan.expert_subject(self.home, state), "Logik")
        for turn in (2, 5, 8):  # every third round by turns
            self.assertEqual(learningplan.expert_subject(self.home, state | {"expert_turn": turn}),
                             subjects[turn // 3])

    def test_growing_refuses_while_experts_have_the_old_architecture(self):
        with self.assertRaises(ValueError):
            learningplan.grow(self.home, layers=2, width=32)

    def test_one_broken_expert_does_not_keep_the_wish_from_the_others(self):
        other = self.home / "experts" / "Sprache"
        learningplan.initialize(other, rounds=1, config=self.home / "config.json",
                                subject="Sprache")
        (self.expert / "plan-current.json").write_text("{broken")  # sorted first: Logik
        learningplan.command(self.home, "pause")
        self.assertEqual(learningplan.read(self.home / "request.json"), {"desired": "pause"})
        self.assertEqual(learningplan.read(other / "request.json"), {"desired": "pause"})

    def test_a_weaker_core_changes_nothing_and_is_not_compared_twice(self):
        calls, plan = self.follow(core_score=3, own_score=5)
        self.assertEqual(calls, ["lesson-review"])
        self.assertNotIn("start", plan)
        self.assertEqual(plan["core_sha256"], learningplan.digest(
            self.home / "rounds/r/review-x/model.npz"))
        self.assertEqual(self.follow(core_score=9, own_score=5)[0], [])  # same core model

    def test_the_expert_continues_from_a_better_core(self):
        (self.expert / "starts").mkdir()
        (self.expert / "starts" / "earlier.npz").write_bytes(b"an earlier core model")
        calls, plan = self.follow(core_score=6, own_score=5)
        self.assertEqual([path.name for path in (self.expert / "starts").iterdir()],
                         [plan["start"]["sha256"] + ".npz"])
        self.assertEqual(calls, ["lesson-review"])
        start = self.expert / plan["start"]["bundle"]
        self.assertEqual(start.read_bytes(), b"learning")  # the core's bundle
        self.assertEqual(plan["history_rounds"], 1)
        self.assertEqual(
            learningplan.previous_bundle(self.expert, self.states[1], plan), start)


@unittest.skipUnless(sys.platform == "linux" and TORCH, "Integrated Linux supervisor")
class ExpertTests(unittest.TestCase):
    def setUp(self):
        roundmemo.enable(self)

    def test_every_round_is_followed_by_one_round_of_a_subject_expert(self):
        import sqlite3

        from ugin import continuous
        from ugin.supervisorctl import Supervisor

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(TINY))
            home = root / "learning"
            learningplan.initialize(home, rounds=2, steps=20, config=root / "config.json",
                                    strategy_mode="adaptive")
            self.assertTrue(learningplan.experts(home)["experts"])
            learningplan.command(home, "run")
            done = learningplan.run(home, max_seconds=900)
            self.assertTrue(done["rounds"][0]["accepted"])
            self.assertEqual((len(done["rounds"]), done["expert_turn"]), (2, 1))
            self.assertTrue(done["expert_due"])  # the second round's expert comes next run
            expert = home / "experts" / done["expert_last"]  # chosen by need
            self.assertEqual(learningplan.plan_at(expert)["subject"], expert.name)
            own = learningplan.read(expert / "state.json")
            self.assertEqual(len(own["rounds"]), 1)
            self.assertEqual(own["level"], 8)  # the whole subject, every level
            data = next((expert / "rounds").glob("*/data.sqlite"))
            with sqlite3.connect(data) as db:
                self.assertEqual(db.execute("SELECT DISTINCT domain FROM samples").fetchall(),
                                 [(expert.name,)])
            # It started from the core's model of that moment.
            self.assertEqual(learningplan.digest(expert / "initial.npz"),
                             done["rounds"][0]["bundle_sha256"])
            status = Supervisor(home).status()
            self.assertEqual(status["experts"],
                             {expert.name: [int(own["rounds"][0]["accepted"]), 1]})
            self.assertIn(f"Fach-Experten (angenommen/Runden): {expert.name} ",
                          continuous.summary({"effective": "stopped", "desired": "stop",
                                              "learning": status}))
            learningplan.command(home, "pause")  # the owner's wish reaches the expert
            self.assertEqual(learningplan.read(expert / "request.json"), {"desired": "pause"})
            with self.assertRaises(ValueError):  # an expert has no experts of its own
                learningplan.experts(expert)
            # The expert is compared with a newer core model, once per model.
            plan, state = learningplan.plan_at(home), learningplan.read(home / "state.json")
            core = learningplan.digest(learningplan.previous_bundle(home, state, plan))
            learningplan.command(home, "run")
            learningplan.follow_core(home, state, plan, expert, own, 600)
            followed = learningplan.plan_at(expert)
            if core == followed["initialize_sha256"]:  # the core did not move
                self.assertNotIn("core_sha256", followed)
            else:
                self.assertEqual(followed["core_sha256"], core)
                report, = (expert / "follows").glob("*/report.json")
                better = learningplan.acceptance_of(learningplan.read(report))[0]
                self.assertEqual(followed.get("start", {}).get("sha256"), core if better else None)


if __name__ == "__main__":
    unittest.main()

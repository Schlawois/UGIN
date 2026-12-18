"""Decision 14 hooks of the lesson plan: topic focus, knowledge rows, review limit."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ugin import learningplan, topics
from ugin.factbase import FactBase
from ugin.modeldata import split_for

DEF_A = "Die Psychologie ist die Wissenschaft vom Erleben und Verhalten des Menschen."
DEF_B = "Psychologie ist die Wissenschaft vom Verhalten und Erleben des Menschen."
CONFIG = {"width": 16, "layers": 1, "heads": 2, "context": 192, "expansion": 3, "checkpoint_blocks": False}


def page(url, text):
    return {"url": url, "title": "Seite", "text": text, "retrieved": 5.0,
            "content_hash": hashlib.sha256(text.encode()).hexdigest(), "links": []}


def filler(name):
    return " " + " ".join(f"Absatz {name}{i} beschreibt Thema {name}{i * 7} genauer." for i in range(12))


class HookTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "config.json").write_text(json.dumps(CONFIG))
        self.home = self.root / "learning"
        learningplan.initialize(self.home, rounds=1, steps=1, config=self.root / "config.json",
                                strategy_mode="adaptive")
        self.data = self.root / "UGINDATA"
        env = mock.patch.dict(os.environ, {"UGIN_HOME": str(self.data)})
        env.start()
        self.addCleanup(env.stop)

    def tearDown(self):
        self.temp.cleanup()

    def prepare(self):
        state = learningplan.read(self.home / "state.json")
        folder = learningplan.prepare_round(self.home, state, learningplan.plan_at(self.home))
        rows = [json.loads(line) for line in (folder / "source.jsonl").read_text().splitlines()]
        return folder, learningplan.read(folder / "round.json"), rows

    def fact(self):
        facts = FactBase(self.data / "knowledge" / "facts.sqlite", defaults=None)
        try:
            facts.add_source("https://www.uni-a.de", "Universität A", "universität", ["Psychologie"])
            facts.add_source("https://www.uni-b.de", "Universität B", "universität", ["Psychologie"])
            wish = facts.add_wish("Psychologie")
            for url, text in (("https://www.uni-a.de/psy", DEF_A + filler("A")),
                              ("https://psy.uni-b.de/def", DEF_B + filler("B"))):
                facts.add_document(url, page(url, text), wish_id=wish)
            self.assertEqual(len(facts.verified_facts()), 1)
        finally:
            facts.close()

    def test_plain_round_is_unchanged_without_wishes_and_facts(self):
        plan_hash = (self.home / "plan.sha256").read_text()
        folder, meta, rows = self.prepare()
        self.assertEqual({r["domain"] for r in rows},  # subjects, recognition, planning
                         {"Mathematik", "Physik", "Programmierung", "Sprache", "Logik", "Forschung",
                          "Fachwahl", "Planung"})
        self.assertIsNone(meta["focus_domain"])
        self.assertIn("keine verwertbare frühere Prüfung", meta["focus_reason"])
        self.assertEqual(meta["review_limit"], 8 * learningplan.REVIEW_PER_DOMAIN)
        self.assertEqual(meta["knowledge"]["errors"], [])
        self.assertEqual(meta["knowledge"]["facts"], 0)
        self.assertFalse((self.data / "knowledge").exists())  # the plan never creates the fact base
        self.assertFalse((folder / "knowledge.json").exists())
        self.assertEqual((self.home / "plan.sha256").read_text(), plan_hash)

    def test_wish_focus_prerequisite_practice_and_fact_rows(self):
        plan_hash = (self.home / "plan.sha256").read_text()
        self.fact()
        topics.wish(self.home, "Psychologie")
        folder, meta, rows = self.prepare()
        train = {r["domain"] for r in rows if split_for(r["family"]) == "train"}
        self.assertEqual(meta["focus_domain"], "Mathematik")  # deepest prerequisite first
        self.assertIn(meta["focus_domain"], train)
        self.assertTrue(meta["focus_reason"].startswith("Voraussetzung für Psychologie: Mathematik"))
        self.assertGreater(meta["knowledge"]["extra"]["Statistik"], 0)
        self.assertNotIn("Psychologie", meta["knowledge"]["extra"])  # no exact generator for it
        wissen = [r for r in rows if r["family"].startswith("wissen:Psychologie:")]
        self.assertEqual(len(wissen), meta["knowledge"]["rows"])
        self.assertGreater(len(wissen), 0)
        self.assertTrue(all("2 unabhängigen Listenquellen" in r["provenance"] for r in wissen))
        self.assertEqual(meta["knowledge"]["facts"], 1)
        snapshot = learningplan.read(folder / "knowledge.json")["snapshot"]
        self.assertEqual(meta["knowledge"]["snapshot_sha256"],
                         hashlib.sha256(learningplan.canonical(snapshot)).hexdigest())
        self.assertEqual(meta["review_limit"],
                         learningplan.REVIEW_PER_DOMAIN * len({r["domain"] for r in rows}))
        self.assertEqual(meta["data_sha256"], learningplan.digest(folder / "data.sqlite"))
        self.assertEqual((self.home / "plan.sha256").read_text(), plan_hash)
        learningplan.plan_at(self.home)  # topics.json and the fact base live outside the pinned plan

    def test_corrupt_topics_and_fact_base_never_stop_learning(self):
        (self.home / "topics.json").write_text("{kaputt")
        (self.data / "knowledge").mkdir(parents=True)
        (self.data / "knowledge" / "facts.sqlite").write_bytes(b"kein sqlite" * 100)
        with mock.patch("sys.stderr"):
            folder, meta, rows = self.prepare()
        self.assertEqual({r["domain"] for r in rows},  # subjects, recognition, planning
                         {"Mathematik", "Physik", "Programmierung", "Sprache", "Logik", "Forschung",
                          "Fachwahl", "Planung"})
        self.assertEqual(len(meta["knowledge"]["errors"]), 2)
        self.assertIsNone(meta["focus_domain"])
        self.assertIn("Themenliste nicht lesbar", meta["focus_reason"])
        with mock.patch("sys.stderr"):
            learningplan.observe_topics(self.home, {"report_sha256": "x"}, {"candidate": {}})

    def test_rejected_knowledge_rows_fall_back_to_the_plain_round(self):
        self.fact()
        real = learningplan.knowledge_rows

        def bad(home, level, rows, context, folder):
            rows, info = real(home, level, rows, context, folder)
            return rows + [dict(rows[0], answer="anders")], info  # prepare rejects the duplicate

        with mock.patch.object(learningplan, "knowledge_rows", side_effect=bad), mock.patch("sys.stderr"):
            folder, meta, rows = self.prepare()
        self.assertFalse(any(r["family"].startswith("wissen:") for r in rows))
        self.assertEqual(meta["knowledge"]["rows"], 0)
        self.assertTrue(meta["knowledge"]["errors"][-1].startswith("prepare:"))
        self.assertFalse((folder / "knowledge.json").exists())

    def test_observe_updates_progress_after_the_round(self):
        topics.wish(self.home, "Statistik")
        domains = {"Mathematik": {"nll": 1.0, "exact": 4, "examples": 4}}
        learningplan.observe_topics(self.home, {"report_sha256": "r1", "focus_domain": "Mathematik"},
                                    {"candidate": {"domains": domains}})
        self.assertEqual(topics.status(self.home)["progress"]["Mathematik"]["streak"], 1)

    def test_review_limit_reaches_the_lesson_review(self):
        folder = self.home / "rounds" / "test"
        folder.mkdir(parents=True)
        (folder / "data.sqlite").write_bytes(b"placeholder")
        learningplan.write(folder / "round.json", {
            "level": 0, "lr": 0.001, "data_sha256": learningplan.digest(folder / "data.sqlite"),
            "review_limit": 72})
        learningplan.command(self.home, "run")
        calls = []

        def task(name, args, *rest, **kwargs):
            calls.append((name, [str(a) for a in args]))
            if name == "lesson-review":
                raise InterruptedError("test stop")

        with (
            mock.patch.object(learningplan, "prepare_round", return_value=folder),
            mock.patch.object(learningplan, "train_command"),
            mock.patch.object(learningplan, "run_training", return_value={"state": "completed"}),
            mock.patch.object(learningplan, "latest", return_value=(1, self.root / "checkpoint.pt")),
            mock.patch.object(learningplan, "bounded_task", side_effect=task),
        ):
            result = learningplan.run(self.home, max_seconds=60)
        self.assertEqual(result["phase"], "stopped")
        self.assertEqual([name for name, _ in calls], ["calibrate", "lesson-review"])
        name, args = calls[1]
        self.assertEqual(args[args.index("--limit") + 1], "72")
        self.assertEqual(learningplan.review_limit([{"domain": d} for d in "abcdefghij"]), 160)


if __name__ == "__main__":
    unittest.main()

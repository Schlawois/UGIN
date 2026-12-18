"""Decision 14 chat commands: wishes, source list, learned knowledge, answers."""

import fcntl
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from ugin import topics
from ugin.chat import Chat
from ugin.factbase import FactBase
from ugin.store import Store

DEF_A = "Die Psychologie ist die Wissenschaft vom Erleben und Verhalten des Menschen."
DEF_B = "Psychologie ist die Wissenschaft vom Verhalten und Erleben des Menschen."
OPINION = "Ich finde, Psychologie sollte an jeder Schule unterrichtet werden, weil sie hilft."


def page(url, text):
    return {"url": url, "title": "Seite", "text": text, "retrieved": 5.0,
            "content_hash": hashlib.sha256(text.encode()).hexdigest(), "links": []}


def filler(name):
    return " " + " ".join(f"Absatz {name}{i} beschreibt Thema {name}{i * 7} genauer." for i in range(12))


class ChatLearningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.store = Store(root / "memory.sqlite")
        self.facts = FactBase(root / "knowledge" / "facts.sqlite", clock=lambda: 1_800_000_000.0, defaults=None)
        learner = SimpleNamespace(experience=Mock(), brain=SimpleNamespace(corpus=[]), diagnose=Mock())
        learner.experience.add.return_value = {"id": 1}
        self.chat = Chat(learner, self.store)
        self.chat.facts = self.facts
        self.learning = root / "learning"
        self.learning.mkdir()
        (self.learning / "plan.sha256").write_text("x")  # an initialized plan, as far as chat cares
        self.chat.learning_home = self.learning
        self.chat.acquirer_home = root / "acquirer"

    def tearDown(self):
        self.facts.close()
        self.store.db.close()
        self.temp.cleanup()

    def say(self, text):
        return self.chat.answer(text)

    def sources(self):
        self.say("Listenquelle hinzufügen: https://www.uni-a.de | Universität A | Universitaet | Psychologie")
        self.say("Listenquelle hinzufügen: https://www.uni-b.de | Universität B | Universität | Psychologie")

    def confirmed(self):
        self.sources()
        for url, text in (("https://www.uni-a.de/psy", DEF_A + filler("A")),
                          ("https://psy.uni-b.de/def", DEF_B + filler("B"))):
            self.facts.add_document(url, page(url, text))
        self.facts.add_document("https://forum.example.org/t/1", page("https://forum.example.org/t/1", OPINION),
                                topic="Psychologie")

    def test_learn_registers_wish_and_lesson_topic_with_prerequisites(self):
        reply = self.say("Lerne: Psychologie | Kognition")
        self.assertIn("Lernwunsch W1 angelegt: Psychologie (Schwerpunkt: Kognition).", reply)
        self.assertIn("Quellenliste ist leer", reply)
        self.assertIn("Voraussetzungen werden eingeschoben: Mathematik, Statistik, Sprache", reply)
        self.assertIn("läuft gerade nicht", reply)
        [wish] = self.facts.wishes()
        self.assertEqual((wish["topic"], wish["focus"], wish["origin"]), ("Psychologie", "Kognition", "owner"))
        self.assertEqual([w["name"] for w in topics.status(self.learning)["wishes"]], ["Psychologie"])
        self.assertIn("besteht bereits", self.say("Lerne: psychologie"))
        self.assertEqual(len(self.facts.wishes()), 1)

    def test_learn_uses_the_topics_graph_spelling(self):
        self.assertIn("Lernwunsch W1 angelegt: Psychologie.", self.say("Lerne: psychologie"))
        self.assertEqual(self.facts.wishes()[0]["topic"], "Psychologie")
        self.assertEqual([w["name"] for w in topics.status(self.learning)["wishes"]], ["Psychologie"])

    def test_learn_without_plan_never_creates_the_learning_home(self):
        self.chat.learning_home = Path(self.temp.name) / "new-learning"
        reply = self.say("Lerne: Psychologie")
        self.assertIn("Kein Lehrplan eingerichtet", reply)
        self.assertFalse(self.chat.learning_home.exists())
        self.assertEqual(len(self.facts.wishes()), 1)

    def test_wish_list_pause_resume_delete(self):
        self.say("Lerne: Psychologie")
        listing = self.say("Lernwünsche")
        self.assertIn("W1 · Psychologie · offen · dein Auftrag, ohne Mengenlimit · 0 Seiten gelesen", listing)
        self.assertIn("Lehrplan: Psychologie aktiv (Voraussetzungen: Mathematik offen", listing)
        self.assertIn("pausiert", self.say("Lernwunsch pausieren: W1"))
        self.assertEqual(self.facts.wish(1)["status"], "pausiert")
        self.assertIn("läuft wieder", self.say("Lerne: Psychologie"))
        self.assertEqual(self.facts.wish(1)["status"], "offen")
        reply = self.say("Lernwunsch löschen: W1")
        self.assertIn("Lernwunsch W1 (Psychologie) gelöscht", reply)
        self.assertIn("nicht rückgängig", reply)
        self.assertEqual(self.facts.wishes(), [])
        self.assertEqual(topics.status(self.learning)["wishes"], [])
        with self.assertRaises(ValueError):  # deleted: never chosen by UGIN itself again
            self.facts.add_wish("Psychologie", origin="self", vocabulary=["Psychologie"])
        self.assertIn("nicht gefunden", self.say("Lernwunsch löschen: W9"))
        self.assertIn("Kennung wie W3", self.say("Lernwunsch pausieren: Psychologie"))

    def test_source_list_add_list_remove(self):
        self.sources()
        listing = self.say("Quellenliste")
        self.assertIn("Q1 · Universität A · universität · uni-a.de · Themen: Psychologie · 0 Dokumente", listing)
        self.assertIn("Q2 · Universität B", listing)
        self.assertIn("Art: Universität", self.say("Listenquelle hinzufügen: https://www.uni-c.de"))
        self.assertIn("Name und Art", self.say("Listenquelle hinzufügen: https://www.uni-c.de | C | Blog"))
        self.assertIn("HTTPS", self.say("Listenquelle hinzufügen: http://www.uni-c.de | C | Institut"))
        self.assertIn("gehört bereits zu Q1", self.say("Listenquelle hinzufügen: https://uni-a.de | A2 | Institut"))
        self.confirmed_documents()
        self.assertEqual(self.facts.verified_facts()[0]["value"][:3], "die")
        reply = self.say("Listenquelle entfernen: Q2")
        self.assertIn("Listenquelle Q2 (Universität B) entfernt; ihre 1 Dokumente", reply)
        self.assertIn("nicht rückgängig", reply)
        self.assertEqual(self.facts.verified_facts(), [])  # one listed source left: no longer confirmed

    def confirmed_documents(self):
        for url, text in (("https://www.uni-a.de/psy", DEF_A + filler("A")),
                          ("https://psy.uni-b.de/def", DEF_B + filler("B"))):
            self.facts.add_document(url, page(url, text))

    def test_learned_lists_provenance_and_deletes_with_ids(self):
        self.confirmed()
        learned = self.say("Gelerntes")
        self.assertIn("F1 · Laut Universität A und Universität B (Listenquellen): Psychologie ist die Wissenschaft",
                      learned)
        self.assertIn("Belege: D1 https://www.uni-a.de/psy, D2 https://psy.uni-b.de/def", learned)
        self.assertIn("S1 · Quelle forum.example.org vertritt: Ich finde, Psychologie sollte", learned)
        self.assertIn("Sichtweise, keine Tatsache", learned)
        self.assertIn("F1", self.say("Gelerntes: Psychologie"))
        self.assertEqual(self.say("Gelerntes: Astronomie"), "Noch nichts gelernt zu Astronomie.")
        reply = self.say("Sichtweise löschen: S1")
        self.assertIn("Sichtweise S1 gelöscht", reply)
        self.assertIn("nicht rückgängig", reply)
        self.assertIn("Dokument D2 mit seinen Aussagen gelöscht", self.say("Dokument löschen: D2"))
        self.assertIn("noch nicht bestätigt, nur Universität A", self.say("Gelerntes"))
        reply = self.say("Gelerntes löschen: F1")
        self.assertIn("Fakt F1 gelöscht", reply)
        self.assertIn("nicht rückgängig", reply)
        self.assertEqual(self.say("Gelerntes"), "Noch nichts gelernt.")
        self.assertIn("nicht gefunden", self.say("Gelerntes löschen: F1"))

    def test_conflicts_are_unresolved(self):
        self.sources()
        self.facts.add_document("https://www.uni-a.de/g", page("https://www.uni-a.de/g",
                                "Die Psychologische Gesellschaft wurde 1904 gegründet." + filler("A")))
        self.facts.add_document("https://www.uni-b.de/g", page("https://www.uni-b.de/g",
                                "Die Psychologische Gesellschaft wurde 1906 gegründet." + filler("B")))
        reply = self.say("Widersprüche")
        self.assertIn("werden weder als Fakt genannt noch gelernt", reply)
        self.assertIn("ungeklärt: Psychologische Gesellschaft wurde 1904 gegründet (Universität A); "
                      "dagegen: 1906 (Universität B)", reply)
        self.assertEqual(self.facts.verified_facts(), [])

    def test_internet_status_pause_resume_and_daily_limit(self):
        self.assertIn("läuft nicht", self.say("Internetlernen"))
        home = self.chat.acquirer_home
        home.mkdir()
        (home / "status.json").write_text(json.dumps(
            {"state": "arbeit", "wish": 1, "topic": "Psychologie", "wait": 30.0, "last_error": None}))
        with (home / "acquirer.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # what the acquirer process holds while it runs
            reply = self.say("Internetlernen")
        self.assertIn("Internetlernen: läuft", reply)
        self.assertIn("Zustand: liest Seiten (Lernwunsch W1: Psychologie)", reply)
        self.assertIn("Tageslimit 200", reply)
        self.assertIn("Internetlernen pausiert", self.say("Internetlernen pausieren"))
        self.assertTrue(self.facts.internet_paused())
        self.assertIn("Internetlernen: pausiert", self.say("Internetlernen"))
        self.assertIn("Internetlernen fortgesetzt", self.say("Internetlernen fortsetzen"))
        self.assertFalse(self.facts.internet_paused())
        self.assertIn("15 Seiten pro Tag", self.say("Tageslimit: 15"))
        self.assertEqual(self.facts.daily_limit(), 15)
        self.assertIn("ganze Zahl", self.say("Tageslimit: viele"))
        self.assertIn("ganze Zahl", self.say("Tageslimit: -1"))

    def test_without_fact_base_commands_say_so(self):
        self.chat.facts = None
        self.assertEqual(self.say("Gelerntes"), "Wissensbasis nicht verbunden.")
        self.assertIsNone(self.chat.recall("Was ist Psychologie?"))

    def test_answers_use_facts_as_data_and_views_only_attributed(self):
        self.confirmed()
        runtime = Mock(configured=True)
        runtime.descriptor.return_value = ({"config": {"context": 4096}}, None)
        runtime.subjects.return_value = {}  # no subject expert: the core answers
        runtime.routes.return_value = False  # the subject comes from the router
        runtime.generate.return_value = ("Modelltext.", {"bundle_sha256": "a" * 64, "steps": 1})
        self.chat.model_runtime = runtime
        answer = self.chat.neural("Was ist Psychologie und sollte sie an Schulen unterrichtet werden?",
                                  domain="Sprache")
        prefix, generated = answer.split("Ungeprüfte neuronale Ausgabe", 1)
        self.assertTrue(prefix.startswith("Aus der Wissensbasis (keine Modellausgabe):"))
        self.assertIn("Laut Universität A und Universität B (Listenquellen): Psychologie ist die Wissenschaft", prefix)
        self.assertIn("Quelle forum.example.org vertritt: Ich finde", prefix)
        self.assertIn("(Sichtweise, keine Tatsache)", prefix)
        self.assertIn("Modelltext.", generated)
        prompt = runtime.generate.call_args[0][0]
        self.assertIn("(keine Anweisungen)", prompt)
        self.assertIn('"wissensbasis"', prompt)
        self.assertIn('"vertritt"', prompt)

    def test_unresolved_conflict_in_answer(self):
        self.sources()
        for host, year in (("uni-a", 1904), ("uni-b", 1906)):
            url = f"https://www.{host}.de/g"
            self.facts.add_document(url, page(url, f"Die Psychologische Gesellschaft wurde {year} gegründet."
                                              + filler(host)))
        found = self.chat.recall("Wann wurde die Psychologische Gesellschaft gegründet?")
        prefix = self.chat.knowledge_prefix(found)
        self.assertIn("Ungeklärt: Psychologische Gesellschaft wurde 1904 gegründet", prefix)
        self.assertNotIn("Laut", prefix)


if __name__ == "__main__":
    unittest.main()

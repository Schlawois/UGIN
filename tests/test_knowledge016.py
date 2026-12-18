import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from ugin.knowledge import Knowledge
from ugin.store import Store


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "state.sqlite"
        self.store = Store(self.path)
        self.knowledge = Knowledge(self.store, clock=lambda: 100.0)

    def tearDown(self):
        self.store.db.close()
        self.temp.cleanup()

    def test_conflicts_survive_restart_without_becoming_truth(self):
        first = self.knowledge.add(
            "Aurora", "Betriebssystem", "Windows", "Besitzer", valid_from=0
        )
        second = self.knowledge.add(
            "aurora", "Betriebssystem", "Linux", "Datei", valid_from=0
        )
        self.store.db.close()
        self.store = Store(self.path)
        self.knowledge = Knowledge(self.store, clock=lambda: 100.0)
        result = self.knowledge.lookup("AURORA")
        self.assertEqual(result["status"], "conflict")
        self.assertEqual({c["id"] for c in result["claims"]}, {first, second})
        self.assertEqual({c["source"] for c in result["claims"]}, {"Besitzer", "Datei"})
        self.assertTrue(all(c["conflict"] for c in result["claims"]))
        self.assertEqual(
            self.knowledge.match("Wie läuft Aurora heute?")[0]["status"], "conflict"
        )

    def test_half_open_time_intervals_and_expiry(self):
        self.knowledge.add(
            "PC", "Ort", "Berlin", "Besitzer", valid_from=0, valid_until=50
        )
        self.knowledge.add(
            "PC", "Ort", "Hamburg", "Besitzer", valid_from=50, valid_until=100
        )
        self.assertEqual(
            self.knowledge.lookup("PC", at=49)["claims"][0]["value"], "Berlin"
        )
        self.assertEqual(
            self.knowledge.lookup("PC", at=50)["claims"][0]["value"], "Hamburg"
        )
        self.assertEqual(self.knowledge.lookup("PC")["status"], "no_current_claim")
        self.assertEqual(self.knowledge.lookup("PC")["historical_claim_count"], 2)

    def test_explicit_correction_preserves_history_and_relationship(self):
        original = self.knowledge.add("PC", "Ort", "Berlin", "Besitzer", valid_from=0)
        revised = self.knowledge.add(
            "PC", "Ort", "Hamburg", "Korrektur", valid_from=50, supersedes=original
        )
        self.assertEqual(
            self.knowledge.lookup("PC", at=10)["claims"][0]["value"], "Berlin"
        )
        self.assertEqual(self.knowledge.lookup("PC")["claims"][0]["id"], revised)
        self.assertIn(
            (revised, original, "supersedes"), self.knowledge.related(revised)["edges"]
        )
        self.assertEqual(
            self.store.execute(
                "SELECT count(*) FROM knowledge_changes WHERE claim_id=?", (original,)
            ).fetchone()[0],
            2,
        )
        with self.assertRaises(ValueError):
            self.knowledge.add("Anderer PC", "Ort", "Köln", "x", supersedes=original)
        self.assertEqual(self.knowledge.lookup("PC")["historical_claim_count"], 2)

    def test_evidence_retraction_and_forgetting_are_distinct(self):
        a = self.knowledge.add("PC", "Ort", "Berlin", "A")
        b = self.knowledge.add("PC", "Ort", "Berlin", "B")
        self.knowledge.link(b, a, "supports")
        self.assertEqual(self.knowledge.lookup("PC")["status"], "unverified")
        self.knowledge.retract(a, "Quelle zurückgezogen")
        self.assertEqual(len(self.knowledge.lookup("PC")["claims"]), 1)
        self.knowledge.forget(a)
        self.assertEqual(self.knowledge.related(b)["edges"], [])
        self.assertEqual(
            self.store.execute(
                "SELECT count(*) FROM knowledge_changes WHERE claim_id=?", (a,)
            ).fetchone()[0],
            0,
        )

    def test_invalid_times_and_cross_subject_corrections_rejected(self):
        for invalid in (float("nan"), float("inf"), True, "morgen"):
            with self.assertRaises(ValueError):
                self.knowledge.add("PC", "Ort", "Berlin", "A", valid_from=invalid)
        with self.assertRaises(ValueError):
            self.knowledge.add("PC", "Ort", "Berlin", "A", valid_from=2, valid_until=1)

    def test_chat_commands_and_conflict_warning_outside_generated_text(self):
        from ugin.chat import Chat

        learner = SimpleNamespace(experience=Mock(), brain=SimpleNamespace(corpus=[]))
        learner.experience.add.return_value = {"id": 1}
        chat = Chat(learner, self.store)
        chat.route(
            'Wissen speichern: {"subject":"Aurora","predicate":"Ort","value":"Berlin","source":"A"}'
        )
        chat.route(
            'Wissen speichern: {"subject":"Aurora","predicate":"Ort","value":"Hamburg","source":"B"}'
        )
        runtime = Mock(configured=True)
        runtime.descriptor.return_value = ({"config": {"context": 256}}, None)
        runtime.subjects.return_value = {}  # no subject expert: the core answers
        runtime.routes.return_value = False  # the subject comes from the router
        runtime.generate.return_value = (
            "Alles eindeutig.",
            {"bundle_sha256": "a" * 64, "steps": 1},
        )
        chat.model_runtime = runtime
        answer = chat.neural("Wo ist Aurora?", domain="Sprache")
        self.assertIn("gedächtniskonflikt zu aurora", answer.casefold())
        self.assertIn("Alles eindeutig.", answer)
        self.assertIn(
            '"status": "conflict"', chat.route('Wissen suchen: {"subject":"Aurora"}')
        )


if __name__ == "__main__":
    unittest.main()

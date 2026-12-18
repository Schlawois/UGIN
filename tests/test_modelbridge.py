import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ugin.common import Denied
from ugin.modelcontext import conversation_prompt
from ugin.modeldata import prepare, prompt, split_for
from ugin.modelworld import evaluate, example, execute, generate


class ModelBridgeTests(unittest.TestCase):
    def test_context_preserves_current_question_and_complete_recent_turns(self):
        # The reviewed model is asked like the curriculum: "[Fach] Frage".
        current = prompt("[Sprache] Was war mein Name?", "Sprache")
        self.assertEqual(conversation_prompt("[Sprache] Was war mein Name?", "Sprache", [], 200),
                         current)
        history = [
            ("user", "Ich heiße Änne."),
            ("assistant", "Hallo Änne."),
            ("user", "Was war mein Name?"),
        ]
        result = conversation_prompt("Was war mein Name?", "Sprache", history, 200)
        self.assertIn("Ich heiße Änne.", result)
        self.assertEqual(result.count("Was war mein Name?"), 1)
        command = conversation_prompt("Frage", "Sprache", [("user", "Modell: Frage")], 100)
        self.assertEqual(command.count("Frage"), 1)
        self.assertTrue(result.endswith(current))
        tight = conversation_prompt(
            "Was war mein Name?", "Sprache", history, len(current.encode()) + 1
        )
        self.assertEqual(tight, current)
        with self.assertRaises(Denied):
            conversation_prompt("Ä" * 100, "Sprache", [], 80)
        self.assertNotIn(
            "SECRET", conversation_prompt("Frage", "Sprache", [("tool", "SECRET")], 100)
        )

    def test_world_corpus_is_reproducible_and_uses_protected_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, db = (Path(tmp) / n for n in ("a.jsonl", "b.jsonl", "data.sqlite"))
            report = generate(a, "maze", 3, 60, 10)
            generate(b, "maze", 3, 60, 10)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            rows = [json.loads(line) for line in a.read_text().splitlines()]
            self.assertEqual(len({r["family"] for r in rows}), 60)
            counts = prepare(a, db, report["required_context"])
            self.assertEqual(counts, report["splits"])
            with self.assertRaises(FileExistsError):
                generate(a, "maze", 3, 3, 10)
            for seed in range(10):
                world, row = example("maze", 3, seed)
                self.assertEqual(world.split, split_for(row["family"]))
                self.assertTrue(execute("maze", world, row["answer"]))

    def test_execution_accepts_alternative_valid_plan_and_rejects_code(self):
        world, row = example("switch", 4, 17)
        self.assertTrue(execute("switch", world, "00" + row["answer"]))
        self.assertFalse(execute("switch", world, "print('hello')"))
        self.assertFalse(execute("switch", world, row["answer"], max_steps=0))

    def test_evaluation_scores_execution_and_requires_eos(self):
        answers = {}
        for seed in range(2000):
            world, row = example("switch", 4, seed)
            answers[prompt(row["question"], row["domain"])] = "00" + row["answer"]

        class OracleFixture:
            config = SimpleNamespace(context=256)

            def generate(self, tokens, maximum):
                answer = answers[bytes(tokens[1:]).decode()]
                return [*answer.encode(), 257]

        # Deliberately a reference fixture, not a claim that a neural model can solve these.
        report = evaluate(OracleFixture(), "switch", 4, 12, 100)
        self.assertEqual(report["solved"], 12)
        families = [r["family"] for r in report["records"]]
        other = evaluate(
            OracleFixture(), "switch", 4, 12, 100, excluded_families=families
        )
        self.assertFalse(set(families) & {r["family"] for r in other["records"]})

        class NoEnd(OracleFixture):
            def generate(self, tokens, maximum):
                return super().generate(tokens, maximum)[:-1]

        self.assertEqual(evaluate(NoEnd(), "switch", 4, 3, 100)["solved"], 0)
        OracleFixture.config = SimpleNamespace(context=4)
        with self.assertRaises(ValueError):
            evaluate(OracleFixture(), "switch", 4, 3, 100)


if __name__ == "__main__":
    unittest.main()

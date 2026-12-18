import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ugin import factbase, knowledgedata
from ugin.common import canonical
from ugin.modeldata import prepare, split_for
from ugin.studydata import rows as study_rows

A, B, C = "https://uni-a.example/x", "https://inst-b.example/y", "https://ges-c.example/z"


def fact(i, subject, value, predicate="definition", domain="Psychologie", sources=(A, B)):
    return {"fact_id": i, "domain": domain, "subject": subject, "predicate": predicate,
            "value": value, "sources": list(sources)}


FACTS = [
    fact(1, "Konditionierung", "Lernen durch Verknüpfung von Reiz und Reaktion"),
    fact(2, "Psychologie", "Wilhelm Wundt", "begründer"),
    fact(3, "Kurzzeitgedächtnis", "etwa sieben Elemente", "kapazität", sources=(A, B, C)),
    fact(4, "Kraft", "Newton", "einheit", "Physik"),
]


class KnowledgeDataTests(unittest.TestCase):
    def test_schema_family_per_fact_and_provenance(self):
        out = knowledgedata.rows(FACTS)
        rows = out["rows"]
        self.assertTrue(rows)
        by_family = {}
        for row in rows:
            self.assertEqual(set(row), {"domain", "question", "answer", "family", "provenance", "license"})
            self.assertTrue(row["question"].startswith("[" + row["domain"] + "] "))
            self.assertEqual(row["license"], "Öffentliche Quellen; nur bestätigter Fakt übernommen")
            self.assertIn(A, row["provenance"])
            self.assertIn(B, row["provenance"])
            by_family.setdefault(row["family"], set()).add(row["answer"])
        # One family per fact, shared by all paraphrases, so no fact spans two splits.
        self.assertEqual(len(by_family), 4)
        self.assertTrue(all(len(v) == 1 for v in by_family.values()))
        self.assertTrue(len(rows) > len(by_family))
        expected = "wissen:Psychologie:" + hashlib.sha256(
            "psychologie|begründer".encode()).hexdigest()[:24]
        self.assertIn(expected, by_family)
        splits = {}
        for row in rows:
            splits.setdefault(row["answer"], set()).add(split_for(row["family"]))
        self.assertTrue(all(len(s) == 1 for s in splits.values()))
        self.assertIn("3 unabhängigen Listenquellen", next(
            r["provenance"] for r in rows if r["answer"] == "etwa sieben Elemente"))

    def test_deterministic_order_and_snapshot_sha(self):
        out = knowledgedata.rows(FACTS)
        again = knowledgedata.rows(list(reversed(FACTS)))
        self.assertEqual(out, again)
        self.assertEqual(out["rows"], sorted(out["rows"], key=lambda r: (r["family"], r["question"])))
        self.assertEqual(out["snapshot_sha256"], hashlib.sha256(canonical(out["snapshot"])).hexdigest())
        self.assertEqual([f["fact_id"] for f in sorted(out["snapshot"], key=lambda f: f["fact_id"])],
                         [1, 2, 3, 4])
        changed = knowledgedata.rows(FACTS[:3])
        self.assertNotEqual(changed["snapshot_sha256"], out["snapshot_sha256"])

    def test_empty_and_garbage_input(self):
        out = knowledgedata.rows([])
        self.assertEqual(out["rows"], [])
        self.assertEqual(out["snapshot"], [])
        self.assertEqual(out["snapshot_sha256"], hashlib.sha256(b"[]").hexdigest())
        self.assertTrue(all(v == [] for v in out["dropped"].values()))
        bad = [None, {"fact_id": 9}, fact("x", "S", "V"), fact(5, "S", "V", sources=(A,)),
               fact(6, "S", "V", sources=(A, A)), fact(7, "S", "V", sources=(A, "ftp://x")),
               fact(8, "", "V"), fact(10, "S", "v" * 161), fact(11, "S", "V", domain="a\nb" * 50)]
        out = knowledgedata.rows(bad)
        self.assertEqual(out["rows"], [])
        self.assertEqual(len(out["dropped"]["invalid"]), len(bad))
        self.assertEqual(knowledgedata.rows("nonsense")["rows"], [])
        with self.assertRaises(ValueError):
            knowledgedata.rows(FACTS, context=1)

    def test_control_characters_stripped_and_whitespace_collapsed(self):
        out = knowledgedata.rows([fact(1, "Reiz\x00‮  und\tReaktion", "ja\x07\nnein")])
        row = out["rows"][0]
        self.assertNotIn("\x00", row["question"])
        self.assertNotIn("‮", row["question"])
        self.assertIn("Reiz und Reaktion", row["question"])
        self.assertEqual(row["answer"], "ja nein")

    def test_conflicts_duplicates_collisions_and_overlong_dropped(self):
        facts = FACTS + [
            fact(20, "Gedächtnis", "Speicher"),
            fact(21, "  gedächtnis ", "Erinnerung"),       # same fact key, other value
            fact(22, "Konditionierung", "Lernen durch Verknüpfung von Reiz und Reaktion"),
            fact(23, "Lange Frage", "x" * 150, "erklärung"),
        ]
        existing = ["[Psychologie]   was ist   KONDITIONIERUNG?"]
        out = knowledgedata.rows(facts, context=192, existing_questions=existing)
        dropped = out["dropped"]
        self.assertEqual({d["fact_id"] for d in dropped["conflict"]}, {20, 21})
        self.assertEqual([d["fact_id"] for d in dropped["duplicate"]], [22])
        self.assertEqual([d["question"] for d in dropped["collision"]],
                         ["[Psychologie] Was ist Konditionierung?"])
        self.assertTrue(dropped["overlong"])
        self.assertTrue(all(d["fact_id"] == 23 for d in dropped["overlong"]))
        answers = {r["answer"] for r in out["rows"]}
        self.assertFalse({"Speicher", "Erinnerung", "x" * 150} & answers)
        self.assertNotIn(23, {f["fact_id"] for f in out["snapshot"]})
        # Never truncated: every kept row fits as it is.
        self.assertTrue(all(r["answer"] in {f["value"] for f in facts} for r in out["rows"]))

    def test_same_question_with_different_answers_is_ambiguous(self):
        # Two facts of different families whose templates coincide: drop every row.
        same = {"kapazität": knowledgedata.TEMPLATES["definition"]}
        with mock.patch.dict(knowledgedata.TEMPLATES, same):
            out = knowledgedata.rows([fact(1, "Ich", "Instanz der Psyche", "definition"),
                                      fact(2, "Ich", "Selbstbild", "kapazität")])
        self.assertEqual(out["rows"], [])
        self.assertEqual(len(out["dropped"]["ambiguous"]), 6)

    def test_aliases_share_the_canonical_family(self):
        a = fact(1, "Ich", "Instanz der Psyche", "definition")
        b = fact(2, "Ich", "Instanz der Psyche", "ist")
        self.assertEqual(knowledgedata.family(a), knowledgedata.family(b))
        alone = knowledgedata.rows([b])["rows"]
        both = knowledgedata.rows([a, b])
        self.assertEqual(both["rows"], knowledgedata.rows([a])["rows"])
        self.assertEqual({r["family"] for r in alone}, {r["family"] for r in both["rows"]})
        self.assertEqual([d["fact_id"] for d in both["dropped"]["duplicate"]], [2])
        out = knowledgedata.rows([a, fact(2, "Ich", "Selbstbild", "ist")])
        self.assertEqual(out["rows"], [])
        self.assertEqual({d["fact_id"] for d in out["dropped"]["conflict"]}, {1, 2})

    def test_every_factbase_predicate_has_dedicated_templates(self):
        values = {"definition": "die Lehre vom Erleben", "gilt als": "Begründer der Disziplin",
                  "gegründet": "1365", "besteht aus": "Wasserstoff und Sauerstoff"}
        self.assertEqual(set(values), set(factbase.PREDICATE_TEXT))
        for i, (predicate, value) in enumerate(sorted(values.items())):
            self.assertIn(predicate, knowledgedata.TEMPLATES)
            out = knowledgedata.rows([fact(i, "Universität Wien", value, predicate)])
            questions = [r["question"] for r in out["rows"]]
            self.assertTrue(1 <= len(questions) <= 3, predicate)
            for question in questions:
                self.assertNotIn(predicate + " von", question)
                self.assertNotIn("„", question)  # never the fallback wording
        out = knowledgedata.rows([fact(9, "Universität Wien", "1365", "gegründet")])
        self.assertEqual(out["rows"][0]["question"],
                         "[Psychologie] In welchem Jahr wurde Universität Wien gegründet?")
        fallback = knowledgedata.rows([fact(9, "Wasser", "100 °C", "Siedepunkt")])["rows"]
        self.assertEqual([r["question"] for r in fallback],
                         ["[Psychologie] Nenne für Wasser die Angabe „Siedepunkt“.",
                          "[Psychologie] Welche Angabe gehört bei Wasser zu „Siedepunkt“?"])

    def test_sources_bounded_in_provenance_and_snapshot(self):
        many = [f"https://quelle{i:04d}.example/" + "p" * 400 for i in range(5000)]
        out = knowledgedata.rows([fact(1, "Lernen", "Verhaltensänderung", sources=many)])
        rows = out["rows"]
        self.assertTrue(rows)
        limit = knowledgedata.MAX_SOURCES * (knowledgedata.LIMITS["source"] + 2) + 100
        self.assertTrue(all(len(r["provenance"]) <= limit for r in rows))
        self.assertIn("5000 unabhängigen Listenquellen", rows[0]["provenance"])
        self.assertTrue(rows[0]["provenance"].endswith("; …"))
        self.assertEqual(out["snapshot"][0]["sources"], sorted(many)[:knowledgedata.MAX_SOURCES])
        self.assertEqual(out["snapshot"][0]["source_count"], 5000)

    def test_modeldata_prepare_accepts_rows_and_whitespace_normalisation_matches(self):
        out = knowledgedata.rows(FACTS + [fact(30, "Lernen", "Verhaltensänderung")],
                                 context=192,
                                 existing_questions=[r["question"] for r in study_rows(0)])
        merged, skipped = knowledgedata.merge(study_rows(0), out["rows"])
        self.assertEqual(skipped, [])
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.jsonl"
            source.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged))
            prepare(source, Path(tmp) / "data.sqlite", 192)
            db = sqlite3.connect(Path(tmp) / "data.sqlite")
            stored = {q for (q,) in db.execute("SELECT normalized FROM questions")}
            db.close()
        self.assertTrue({knowledgedata.normalize(r["question"]) for r in out["rows"]} <= stored)
        # A whitespace/case variant is exactly what prepare would reject: we drop it first.
        variant = "[Psychologie]  WAS  ist Lernen?"
        self.assertIn(knowledgedata.normalize(variant), stored)

    def test_merge_skips_conflicts_and_never_raises(self):
        base = [{"domain": "Logik", "question": "[Logik] Werte aus: wahr.", "answer": "wahr",
                 "family": "f1", "provenance": "p", "license": "l"}]
        additions = [
            dict(base[0]),
            dict(base[0], question="[Logik]  werte aus:  WAHR.", answer="falsch"),
            dict(base[0], question="[Logik] Neu?", family="f2"),
            dict(base[0], question="[Logik] neu?", family="f3"),
            {"domain": "Logik"},
            None,
        ]
        merged, skipped = knowledgedata.merge(base, additions)
        self.assertEqual([r["family"] for r in merged], ["f1", "f2"])
        self.assertEqual([s["reason"] for s in skipped],
                         ["duplicate", "conflict", "conflict", "invalid", "invalid"])
        self.assertEqual(len(base), 1)

    def test_merge_skips_what_prepare_would_reject(self):
        good = {"domain": "Logik", "question": "[Logik] Gut?", "answer": "ja",
                "family": "g", "provenance": "p", "license": "l"}
        bad = [dict(good, domain="", question="[X] a?"), dict(good, question="[X] b?", answer="  "),
               dict(good, question="[X] c?", family=" "), dict(good, question="[X] d?", provenance=""),
               dict(good, question="[X] e?", license="\t"), dict(good, question="[X] f?", answer=1)]
        long = dict(good, question="[Logik] Lang?", answer="x" * 300)
        merged, skipped = knowledgedata.merge([], bad + [long, good], context=192)
        self.assertEqual(merged, [good])
        self.assertEqual([s["reason"] for s in skipped], ["invalid"] * 6 + ["overlong"])
        # Answer-only rows (empty question) stay valid, exactly as prepare allows them.
        merged, skipped = knowledgedata.merge([], [dict(good, question="")])
        self.assertEqual((len(merged), skipped), (1, []))
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.jsonl"
            additions = bad + [long, good, dict(good, question="")]
            merged, skipped = knowledgedata.merge(study_rows(0), additions, context=192)
            self.assertEqual(len(merged), len(study_rows(0)) + 2)
            source.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged))
            prepare(source, Path(tmp) / "data.sqlite", 192)


if __name__ == "__main__":
    unittest.main()

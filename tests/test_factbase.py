import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from ugin.factbase import (
    DEFAULT_SOURCES,
    KINDS,
    VISIT_RETRIES,
    FactBase,
    default_path,
    extract_perspectives,
    extract_statements,
)

DEF_A = "Die Psychologie ist die Wissenschaft vom Erleben und Verhalten des Menschen."
DEF_B = "Psychologie ist die Wissenschaft vom Verhalten und Erleben des Menschen."


def page(url, text, title="Seite"):
    return {"url": url, "title": title, "text": text, "retrieved": 5.0,
            "content_hash": hashlib.sha256(text.encode()).hexdigest(), "links": []}


def filler(name):
    return " " + " ".join(f"Absatz {name}{i} beschreibt Thema {name}{i * 7} genauer." for i in range(12))


class FactBaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.now = 1_800_000_000.0
        self.fb = self.open("facts.sqlite")

    def open(self, name):
        fb = FactBase(Path(self.temp.name) / "k" / name, clock=lambda: self.now, defaults=None)
        fb.add_source("https://www.uni-a.de", "Universität A", "universität", ["Psychologie"])
        fb.add_source("https://www.uni-b.de", "Universität B", "universität", ["Psychologie"])
        fb.add_source("https://www.institut-c.de", "Institut C", "institut", ["Medizin"])
        return fb

    def tearDown(self):
        self.fb.close()
        self.temp.cleanup()

    def add(self, url, text, fb=None, wish=None):
        return (fb or self.fb).add_document(url, page(url, text), wish_id=wish)

    def facts(self, fb=None):
        return (fb or self.fb).learned()["fakten"]

    def test_unlisted_source_never_yields_statements_or_facts(self):
        text = DEF_A + " Ich finde, Psychologie sollte mehr Statistik lehren, weil Daten zählen."
        for url in ("https://forum.example.org/t/1", "https://andere.example.net/x"):
            result = self.add(url, text)
            self.assertIsNone(result["document"])
            self.assertIn(result["kind"], ("perspective", "ignored"))
        self.assertEqual(self.fb.db.execute("SELECT COUNT(*) FROM statements").fetchone()[0], 0)
        self.assertEqual(self.fb.db.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 0)
        self.assertEqual(self.facts(), [])
        self.assertEqual(self.fb.verified_facts(), [])
        self.assertTrue(self.fb.learned()["sichtweisen"])

    def test_single_then_two_independent_sources(self):
        self.add("https://www.uni-a.de/psy", DEF_A + filler("A"))
        [fact] = self.facts()
        self.assertEqual(fact["status"], "einzelquelle")
        self.add("https://psychologie.uni-b.de/was", DEF_B + filler("B"))
        [fact] = self.facts()
        self.assertEqual(fact["status"], "bestätigt")
        self.assertEqual({s["institution"] for s in fact["sources"]}, {"Universität A", "Universität B"})
        self.assertEqual(self.fb.match("Was ist Psychologie?")["gesicherte_fakten"][0]["quellen"],
                         ["Universität A", "Universität B"])

    def test_same_institution_and_near_duplicates_count_once(self):
        self.add("https://www.uni-a.de/psy", DEF_A + filler("A"))
        self.add("https://psy.uni-a.de/def", DEF_B + filler("Z"))  # same institution, subdomain
        self.assertEqual(self.facts()[0]["status"], "einzelquelle")
        copied = DEF_A + filler("A") + " Kleine Ergänzung."  # press release copied by another source
        self.add("https://www.uni-b.de/kopie", copied)
        self.assertEqual(self.facts()[0]["status"], "einzelquelle")
        self.add("https://www.institut-c.de/eigen", DEF_B + filler("C"))
        self.assertEqual(self.facts()[0]["status"], "bestätigt")

    def test_differently_worded_definitions_are_no_contradiction(self):
        self.add("https://www.uni-a.de/psy", DEF_A + filler("A"))
        self.add("https://www.uni-b.de/kog",
                 "Psychologie ist eine empirische Disziplin an Hochschulen." + filler("B"))
        self.assertEqual([f["status"] for f in self.facts()], ["einzelquelle", "einzelquelle"])
        self.assertEqual(self.fb.conflicts(), [])

    def test_confirmed_opposing_claims_stay_open(self):
        fb = self.fb
        fb.add_source("https://www.uni-d.de", "Universität D", "universität", ["Astronomie"])
        claim_a, claim_b = "Pluto gilt als Zwergplanet am Rand des Sonnensystems.", "Pluto gilt als neunter Planet."
        self.add("https://www.uni-a.de/p", claim_a + filler("A"))
        self.add("https://www.uni-b.de/p", claim_a + filler("B"))
        self.add("https://www.institut-c.de/p", claim_b + filler("C"))
        self.add("https://www.uni-d.de/p", claim_b + filler("D"))
        self.assertEqual([f["status"] for f in self.facts()], ["offen_widerspruch"] * 2)
        self.assertEqual(len(fb.conflicts()), 2)
        match = fb.match("Was ist Pluto?")
        self.assertEqual(match["gesicherte_fakten"], [])
        self.assertEqual(len(match["offene_widersprueche"]), 2)
        self.assertEqual(fb.verified_facts(), [])

    def test_contradiction_stays_open(self):
        self.add("https://www.uni-a.de/g", "Die Universität Heidelberg wurde 1386 gegründet." + filler("A"))
        self.add("https://www.uni-b.de/g", "Die Universität Heidelberg wurde 1386 gegründet." + filler("B"))
        self.assertEqual(self.facts()[0]["status"], "bestätigt")
        self.add("https://www.institut-c.de/g", "Die Universität Heidelberg wurde 1385 gegründet." + filler("C"))
        self.assertEqual({f["status"] for f in self.facts()}, {"offen_widerspruch"})
        [first, second] = self.fb.conflicts()
        self.assertEqual(first["contradicted_by"][0]["value"], "1385")
        self.assertEqual(self.fb.verified_facts(), [])
        match = self.fb.match("Wann wurde die Universität Heidelberg gegründet?")
        self.assertEqual(match["gesicherte_fakten"], [])
        self.assertEqual(len(match["offene_widersprueche"]), 2)

    def test_removing_a_source_downgrades(self):
        self.add("https://www.uni-a.de/psy", DEF_A + filler("A"))
        self.add("https://www.uni-b.de/psy", DEF_B + filler("B"))
        self.assertEqual(self.facts()[0]["status"], "bestätigt")
        b = next(s["id"] for s in self.fb.sources() if s["name"] == "Universität B")
        self.assertTrue(self.fb.remove_source(b))
        self.assertEqual(self.facts()[0]["status"], "einzelquelle")
        self.assertIsNone(self.fb.source_for("https://www.uni-b.de/psy"))
        self.assertEqual(self.add("https://www.uni-b.de/neu", DEF_B)["kind"], "ignored")

    def test_perspective_redaction_holder_and_flags(self):
        text = ("Ich finde, Psychologie sollte mehr Statistik lehren, schrieb @max_77 an max@example.org. "
                "Peter Müller schrieb, wir glauben an Psychologie als Hilfe. "
                "Ruf an unter +49 170 1234567, meint u/anon_x, Psychologie ist Unsinn, weil ja. "
                "Psychologie-Gegner sind Abschaum und sollten vernichten werden, finde ich.")
        url = "https://www.reddit.com/r/psychology/comments/abc/title"
        result = self.fb.add_document(url, page(url, text), topic="Psychologie")
        self.assertEqual(result["kind"], "perspective")
        self.assertEqual(result["holder"], "reddit.com/r/psychology")
        views = self.fb.learned()["sichtweisen"]
        self.assertEqual(len(views), 3)
        joined = " ".join(v["claim"] for v in views)
        for secret in ("@max_77", "max@example.org", "Peter Müller", "1234567", "u/anon_x"):
            self.assertNotIn(secret, joined)
        self.assertTrue(all(v["holder"] == "reddit.com/r/psychology" for v in views))
        self.assertTrue(all(v["text"].startswith("Quelle reddit.com/r/psychology vertritt") for v in views))
        self.assertEqual({v["category"] for v in views} - {"meinung", "gruppe", "glaube", "argument"}, set())
        text2 = "Psychologie-Gegner sind Abschaum, man sollte sie vernichten, finde ich wirklich."
        self.fb.add_document("https://board.example.org/t", page("https://board.example.org/t", text2),
                             topic="Psychologie")
        flagged = [v for v in self.fb.learned()["sichtweisen"] if v["flags"]]
        self.assertEqual(flagged[0]["flags"], {"abwertend": True, "extrem": True})
        self.assertIn("nicht übernommen", flagged[0]["label"])
        rendered = self.fb.match("Was denken Leute über Psychologie-Gegner und Psychologie?", limit=10)
        hints = [s for s in rendered["sichtweisen"] if "hinweis" in s]
        self.assertTrue(hints and all("nicht übernommen" in s["hinweis"] for s in hints))
        self.assertTrue(self.fb.delete_perspective(flagged[0]["id"]))
        self.assertFalse(any(v["flags"] for v in self.fb.learned()["sichtweisen"]))

    def test_person_hosting_never_becomes_holder_or_url(self):
        text = "Ich finde, Psychologie sollte mehr Statistik lehren, weil Daten zählen."
        cases = {
            "https://maxmustermann.wordpress.com/2026/10/psy": ("wordpress.com", "https://wordpress.com/"),
            "https://janedoe.substack.com/p/x": ("substack.com", "https://substack.com/"),
            "https://x.com/maxmuster/status/1": ("x.com", "https://x.com/"),
            "https://www.reddit.com/user/anon_x/comments/abc/t": ("reddit.com", "https://reddit.com/"),
            "https://mastodon.social/@heidi/123": ("mastodon.social", "https://mastodon.social/"),
            "https://forum.example.org/members/kurt.12/": ("forum.example.org", "https://forum.example.org/"),
            "https://board.example.net/viewtopic.php?t=5&user=lena": (
                "board.example.net", "https://board.example.net/viewtopic.php?t=5"),
        }
        for i, (url, (holder, public)) in enumerate(cases.items()):
            result = self.fb.add_document(url, page(url, text + f" Beitrag {i}."), topic="Psychologie")
            self.assertEqual(result["holder"], holder)
            [view] = [v for v in self.fb.learned()["sichtweisen"] if v["id"] == result["perspectives"][0]]
            self.assertEqual((view["holder"], view["url"]), (holder, public))
        everything = json.dumps([self.fb.learned(), self.fb.match("Psychologie Statistik Daten", limit=20)])
        for person in ("maxmustermann", "janedoe", "maxmuster", "anon_x", "heidi", "kurt", "lena"):
            self.assertNotIn(person, everything)
        stored = json.dumps([list(r) for r in self.fb.db.execute("SELECT * FROM perspectives")])
        self.assertNotIn("anon_x", stored)

    def test_plain_belief_is_an_opinion_not_faith(self):
        def category(text):
            return extract_perspectives(text, "Psychologie")[0]["category"]

        self.assertEqual(category("Ich glaube, Psychologie sollte mehr Statistik lehren."), "meinung")
        self.assertEqual(category("I believe Psychologie should teach statistics."), "meinung")
        self.assertEqual(category("Ich glaube, Gott hat die Psychologie nicht nötig."), "glaube")
        self.assertEqual(category("Unsere Kirche sollte Psychologie ernst nehmen."), "glaube")

    def test_deleted_perspective_and_document_stay_deleted(self):
        url = "https://board.example.org/t/9"
        text = "Ich finde, Psychologie sollte mehr Statistik lehren."
        [pid] = self.fb.add_document(url, page(url, text), topic="Psychologie")["perspectives"]
        self.assertTrue(self.fb.delete_perspective(pid))
        again = self.fb.add_document(url, page(url, text), topic="Psychologie")
        self.assertEqual((again["kind"], again["perspectives"]), ("ignored", []))
        self.assertEqual(self.fb.learned()["sichtweisen"], [])
        doc = self.add("https://www.uni-a.de/psy", DEF_A + filler("A"))["document"]
        self.assertTrue(self.fb.delete_document(doc))
        self.assertTrue(self.fb.has_url("https://www.uni-a.de/psy"))  # never read again
        self.assertEqual(self.add("https://www.uni-a.de/psy", DEF_A + filler("A2"))["kind"], "ignored")
        self.assertEqual(self.fb.db.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 0)
        self.assertFalse(self.fb.delete_document(doc))
        self.assertFalse(self.fb.delete_perspective(pid))

    def test_visits_per_wish_with_network_retries(self):
        a, b = self.fb.add_wish("Psychologie"), self.fb.add_wish("Medizin")
        url = "https://www.uni-a.de/psy"
        self.assertFalse(self.fb.visited(url, a))
        self.fb.note_visit(url, a, "fehler")
        self.assertTrue(self.fb.visited(url, a))
        self.assertFalse(self.fb.visited(url, b))  # another wish may judge the page differently
        for i in range(VISIT_RETRIES):
            self.assertFalse(self.fb.visited(url, b))
            self.fb.note_visit(url, b, "netzfehler")
        self.assertTrue(self.fb.visited(url, b))
        self.fb.delete_wish(a)
        self.assertEqual(self.fb.db.execute("SELECT COUNT(*) FROM visits WHERE wish_id=?", (a,)).fetchone()[0], 0)

    def test_deletes_cascade_and_fact_stays_deleted(self):
        a = self.add("https://www.uni-a.de/psy", DEF_A + filler("A"))["document"]
        self.add("https://www.uni-b.de/psy", DEF_B + filler("B"))
        self.assertTrue(self.fb.delete_document(a))
        self.assertEqual(self.facts()[0]["status"], "einzelquelle")
        self.assertEqual(self.fb.db.execute("SELECT COUNT(*) FROM statements").fetchone()[0], 1)
        fact = self.facts()[0]["id"]
        self.assertTrue(self.fb.delete_fact(fact))
        self.assertEqual(self.facts(), [])
        self.add("https://www.uni-a.de/psy", DEF_A + filler("A"))  # re-read: not learned again
        self.add("https://www.institut-c.de/psy", DEF_B + filler("C"))
        self.assertEqual(self.facts(), [])
        self.assertEqual(self.fb.db.execute("SELECT COUNT(*) FROM fact_evidence").fetchone()[0], 0)

    def test_budget_counts_only_self_and_owner_is_unlimited(self):
        self.assertEqual(self.fb.daily_limit(), 200)
        self.fb.set_daily_limit(2)
        for _ in range(5):
            self.fb.record_read("owner")
        self.assertTrue(self.fb.may_read("self"))
        self.fb.record_read("self")
        self.fb.record_read("self")
        self.assertEqual((self.fb.reads_today("self"), self.fb.reads_today("owner")), (2, 5))
        self.assertFalse(self.fb.may_read("self"))
        self.assertTrue(self.fb.may_read("owner"))
        self.now += 86400
        self.assertTrue(self.fb.may_read("self"))
        with self.assertRaises(ValueError):
            self.fb.record_read("model")
        with self.assertRaises(ValueError):
            self.fb.set_daily_limit(-1)
        self.assertFalse(self.fb.internet_paused())
        self.fb.pause_internet()
        self.assertTrue(self.fb.internet_paused())
        self.fb.resume_internet()
        self.assertFalse(self.fb.internet_paused())

    def test_verified_facts_shape_and_domain(self):
        wish = self.fb.add_wish("Psychologie")
        self.add("https://www.uni-a.de/psy", DEF_A + filler("A"), wish=wish)
        self.add("https://www.uni-b.de/psy", DEF_B + filler("B"), wish=wish)
        self.add("https://www.uni-a.de/g", "Die Universität Heidelberg wurde 1386 gegründet." + filler("G"))
        [row] = self.fb.verified_facts()
        self.assertEqual(set(row), {"fact_id", "domain", "subject", "predicate", "value", "sources"})
        self.assertEqual((row["domain"], row["subject"], row["predicate"]), ("Psychologie", "Psychologie", "definition"))
        self.assertIsInstance(row["fact_id"], int)
        self.assertEqual(row["sources"], ["https://www.uni-a.de/psy", "https://www.uni-b.de/psy"])
        self.assertEqual(self.fb.verified_facts("psychologie"), [row])
        self.assertEqual(self.fb.verified_facts("Medizin"), [])
        # A deleted wish or a retyped case variant keeps the domain (stable training families).
        self.fb.delete_wish(wish)
        self.assertEqual(self.fb.verified_facts()[0]["domain"], "Psychologie")
        again = self.fb.add_wish("psychologie")
        self.add("https://www.uni-a.de/psy2", "Psychologie besteht aus vielen Teilgebieten." + filler("Q"), wish=again)
        self.add("https://www.uni-b.de/psy2", "Psychologie besteht aus vielen Teilgebieten." + filler("R"), wish=again)
        self.assertEqual({r["domain"] for r in self.fb.verified_facts()}, {"Psychologie"})

    def test_deterministic_results(self):
        other = self.open("second.sqlite")
        try:
            for fb in (self.fb, other):
                self.add("https://www.uni-a.de/g", "Die Universität Heidelberg wurde 1386 gegründet." + filler("A"), fb)
                self.add("https://www.uni-b.de/psy", DEF_B + filler("B"), fb)
                self.add("https://www.institut-c.de/psy", DEF_A + filler("C"), fb)
                self.add("https://www.uni-b.de/g", "Die Universität Heidelberg wurde 1385 gegründet." + filler("D"), fb)
                fb.recompute()
            self.assertEqual(self.fb.learned(), other.learned())
            self.assertEqual(self.fb.match("Psychologie Heidelberg"), other.match("Psychologie Heidelberg"))
        finally:
            other.close()

    def test_sources_hosts_and_wishes(self):
        with self.assertRaises(ValueError):
            self.fb.add_source("http://www.uni-x.de", "X", "universität")
        with self.assertRaises(ValueError):
            self.fb.add_source("https://uni-a.de/andere", "Doppelt", "universität")
        with self.assertRaises(ValueError):
            self.fb.add_source("https://www.uni-y.de", "Y", "verein")
        sid = self.fb.add_source("https://www.Universität-X.DE/start", "X", "sonstige", ["A", " "])
        src = next(s for s in self.fb.sources() if s["id"] == sid)
        self.assertEqual(src["hosts"], ["universität-x.de".encode("idna").decode()])
        self.assertEqual(src["topics"], ["A"])
        self.assertEqual(self.fb.source_for("https://psy.universität-x.de/a")["id"], sid)
        self.assertIsNone(self.fb.source_for("https://fake-uni-a.de/x"))
        self.assertIsNone(self.fb.source_for("https://uni-a.de.evil.example/x"))
        w = self.fb.add_wish("Psychologie", origin="self")
        self.assertEqual(self.fb.add_wish("  psychologie ", origin="owner"), w)
        self.assertEqual(self.fb.wish(w)["origin"], "owner")
        self.assertTrue(self.fb.set_wish_status(w, "erledigt"))
        self.assertNotEqual(self.fb.add_wish("Psychologie"), w)
        with self.assertRaises(ValueError):
            self.fb.set_wish_status(w, "unbekannt")
        self.assertTrue(self.fb.delete_wish(w))
        self.assertEqual(len(self.fb.wishes()), 1)

    def test_seed_once_and_private_directory(self):
        data = json.loads(DEFAULT_SOURCES.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(data["quellen"]), 25)
        path = Path(self.temp.name) / "seed" / "facts.sqlite"
        fb = FactBase(path, clock=lambda: self.now)
        try:
            sources = fb.sources()
            self.assertEqual(len(sources), len(data["quellen"]))
            self.assertTrue(all(s["kind"] in KINDS for s in sources))
            fb.remove_source(sources[0]["id"])
        finally:
            fb.close()
        fb = FactBase(path, clock=lambda: self.now)
        try:
            self.assertEqual(len(fb.sources()), len(data["quellen"]) - 1)
        finally:
            fb.close()
        self.assertEqual(stat.S_IMODE(os.stat(path.parent).st_mode), 0o700)
        self.assertEqual(default_path("/x"), Path("/x/knowledge/facts.sqlite"))

    def test_extractor_is_narrow(self):
        self.assertEqual(extract_statements("Heute ist der Himmel blau. Das ist eine Frage. Ist das so?"), [])
        self.assertEqual(extract_statements("Lorem ipsum dolor sit amet, consectetur adipiscing."), [])
        [s] = extract_statements("Unter Kognition versteht man die Gesamtheit geistiger Prozesse.")
        self.assertEqual((s["subject"], s["predicate"]), ("Kognition", "definition"))


if __name__ == "__main__":
    unittest.main()

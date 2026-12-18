import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, quote, urlsplit

from ugin import acquirer, topics
from ugin.acquirer import MAX_BACKOFF, NO_HITS_WAIT, TICK, WORK_WAIT, KnowledgeAcquirer
from ugin.common import Denied
from ugin.factbase import FactBase
from ugin.webreader import AutonomousReader

DEF_A = "Die Psychologie ist die Wissenschaft vom Erleben und Verhalten des Menschen."
DEF_B = "Psychologie ist die Wissenschaft vom Verhalten und Erleben des Menschen."
OPINION = "Ich finde, Psychologie sollte an jeder Schule unterrichtet werden, weil sie hilft."


class FakeWeb:
    """Search pages by query, content pages by URL; no network."""

    def __init__(self):
        self.results = {}  # query -> [urls]
        self.pages = {}  # url -> text or Exception
        self.fetched, self.methods = [], []
        self.fail = None
        self.bot = False  # DuckDuckGo answers with its bot check
        self.titles, self.redirects, self.robots = {}, {}, {}  # url -> title / final url; host -> robots.txt
        self.after = {}  # url -> called once that page was read (owner acts meanwhile)

    def fetch(self, url):
        self.fetched.append(url)
        if self.fail:
            raise self.fail
        p = urlsplit(url)
        if p.hostname == "html.duckduckgo.com":
            q = parse_qs(p.query)["q"][0]
            links = ["https://duckduckgo.com/l/?uddg=" + quote(u, safe="") for u in self.results.get(q, [])]
            text = "Unfortunately, bots use DuckDuckGo too." if self.bot else ""
            return {"url": url, "title": "DDG", "text": text, "links": links, "content_hash": url}
        if p.hostname == "de.wikipedia.org" and p.path == "/w/index.php":
            return {"url": url, "title": "Suche", "text": "", "links": self.results.get("wiki", []),
                    "content_hash": url}
        url = self.redirects.get(url, url)
        text = self.pages.get(url)
        if isinstance(text, Exception):
            raise text
        if text is None:
            raise Denied("Quelle antwortet mit HTTP 404.")
        links = self.results.get("links:" + url, [])
        self.after.pop(url, lambda: None)()
        return {"url": url, "title": self.titles.get(url, "Psychologie"), "text": text, "links": links,
                "content_hash": hashlib.sha256(text.encode()).hexdigest()}

    def request(self, url, method="GET", body=None):
        self.methods.append(method)
        if self.fail:
            raise self.fail
        body = self.robots.get(urlsplit(url).hostname, "")
        return {"url": url, "status": 200, "content_type": "text/plain", "body": body.encode()}


def filler(name):
    return " " + " ".join(f"Absatz {name}{i} beschreibt Psychologie {name}{i * 7} genauer." for i in range(12))


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


class AcquirerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.clock = Clock()
        self.fb = FactBase(Path(self.temp.name) / "facts.sqlite", clock=self.clock, defaults=None)
        self.fb.add_source("https://www.uni-a.de", "Universität A", "universität", ["Psychologie"])
        self.fb.add_source("https://www.uni-b.de", "Universität B", "universität", ["Psychologie"])
        self.web = FakeWeb()
        self.reader = AutonomousReader(fetch=self.web.fetch, request=self.web.request,
                                       clock=self.clock, sleep=self.clock.sleep)
        self.acq = KnowledgeAcquirer(self.fb, self.reader, clock=self.clock, sleep=self.clock.sleep)

    def tearDown(self):
        self.fb.close()
        self.temp.cleanup()

    def world(self):
        self.web.results["site:uni-a.de Psychologie"] = ["https://www.uni-a.de/psy"]
        self.web.results["site:uni-b.de Psychologie"] = ["https://psy.uni-b.de/def"]
        self.web.results["Psychologie"] = ["https://forum.example.org/t/1", "https://www.uni-a.de/psy"]
        self.web.pages["https://www.uni-a.de/psy"] = DEF_A + filler("A")
        self.web.pages["https://psy.uni-b.de/def"] = DEF_B + filler("B")
        self.web.pages["https://forum.example.org/t/1"] = DEF_A + " " + OPINION

    def test_owner_wish_confirms_fact_and_collects_perspective(self):
        self.world()
        wish = self.fb.add_wish("Psychologie")
        result = self.acq.step()
        self.assertEqual(result["state"], "arbeit")
        [fact] = self.fb.verified_facts()
        self.assertEqual(fact["domain"], "Psychologie")
        self.assertEqual(sorted(fact["sources"]), ["https://psy.uni-b.de/def", "https://www.uni-a.de/psy"])
        views = self.fb.learned()["sichtweisen"]
        self.assertEqual([v["holder"] for v in views], ["forum.example.org"])
        self.assertEqual(self.fb.reads_today("owner"), result["reads"])
        self.assertEqual(self.fb.reads_today("self"), 0)
        self.assertEqual(set(self.web.methods), {"GET"})
        self.assertEqual(result["wait"], WORK_WAIT)  # a working wish never hammers the providers
        self.assertEqual(self.acq.step()["state"], "arbeit")  # nothing new: wish done
        self.assertEqual(self.fb.wish(wish)["status"], "erledigt")
        self.assertEqual(self.acq.step()["state"], "leer")

    def test_wikipedia_only_discovers_links_to_listed_hosts(self):
        self.web.results["wiki"] = ["https://de.wikipedia.org/wiki/Psychologie"]
        self.web.results["links:https://de.wikipedia.org/wiki/Psychologie"] = [
            "https://www.uni-a.de/psy", "https://psy.uni-b.de/def#x", "https://blog.example.org/p"]
        self.web.pages["https://de.wikipedia.org/wiki/Psychologie"] = DEF_B + " Mehr Psychologie."
        self.web.pages["https://www.uni-a.de/psy"] = DEF_A + filler("A")
        self.web.pages["https://psy.uni-b.de/def"] = DEF_B + filler("B")
        self.fb.add_wish("Psychologie")
        self.acq.step()
        [fact] = self.fb.verified_facts()
        self.assertNotIn("wikipedia", " ".join(fact["sources"]))
        self.assertNotIn("https://blog.example.org/p", self.web.fetched)
        self.assertEqual(self.fb.learned()["sichtweisen"], [])

    def test_self_budget_waits_and_owner_is_unlimited(self):
        self.world()
        self.fb.set_daily_limit(1)
        self.fb.add_wish("Psychologie", origin="self")
        result = self.acq.step()
        self.assertEqual(result["state"], "budget")
        self.assertEqual(self.fb.reads_today("self"), 1)
        self.assertGreater(result["wait"], 0)
        self.assertEqual(self.acq.step()["state"], "budget")
        self.assertEqual(self.fb.reads_today("self"), 1)
        self.fb.set_daily_limit(0)
        self.fb.add_wish("Kognition Psychologie")
        self.web.results["site:uni-a.de Kognition Psychologie"] = ["https://www.uni-a.de/kog"]
        self.web.pages["https://www.uni-a.de/kog"] = "Kognition und Psychologie: " + DEF_A
        owner = self.acq.step()
        self.assertEqual(owner["topic"], "Kognition Psychologie")
        self.assertGreater(self.fb.reads_today("owner"), 0)
        self.assertEqual(self.fb.reads_today("self"), 1)

    def test_run_waits_on_thermal_and_never_raises(self):
        self.world()
        self.fb.add_wish("Psychologie")
        stop = threading.Event()
        temps = iter([True, True, False])

        class Thermal:
            interval, readings = 3.0, [91.0]

            def update(self, now):
                return next(temps, False), False

        self.acq.thermal = Thermal()
        waits, slices = [], []

        def sleep(seconds):  # one entry per wait: (step, state, seconds)
            slices.append(seconds)
            entry = (self.acq.state["steps"], self.acq.state["state"], self.acq.state["wait"])
            if entry not in waits:
                waits.append(entry)
            if self.acq.state["state"] == "arbeit":
                stop.set()

        self.acq.sleep = sleep
        self.acq.run(stop)
        self.assertEqual([w[1:] for w in waits[:2]], [("warm", 3.0), ("warm", 3.0)])
        self.assertEqual(slices[:6], [TICK] * 6)
        self.assertEqual(len(self.fb.verified_facts()), 1)
        self.assertEqual(self.acq.status()["state"], "gestoppt")

    def test_network_errors_back_off_exponentially(self):
        self.world()
        self.fb.add_wish("Psychologie")
        self.web.fail = OSError("offline")
        stop = threading.Event()
        waits, slices = [], []

        def sleep(seconds):  # one entry per wait: (step, seconds)
            slices.append(seconds)
            entry = (self.acq.state["steps"], self.acq.state["wait"])
            if not waits or waits[-1] != entry:
                waits.append(entry)
            if len(waits) >= 10:
                stop.set()

        self.acq.sleep = sleep
        self.acq.run(stop)
        self.assertEqual([w for _, w in waits[:9]], [30, 60, 120, 240, 480, 960, 1920, 3600, 3600])
        self.assertEqual(max(slices), TICK)
        self.assertEqual(MAX_BACKOFF, 3600)
        self.assertEqual(self.fb.wish(1)["status"], "läuft")

    def test_retry_and_pause_are_waits(self):
        self.world()
        self.fb.add_wish("Psychologie")
        self.web.fail = Denied("DNS-Auflösungsbudget erschöpft.")
        self.assertEqual(self.acq.step()["state"], "warten")
        self.web.fail = None
        self.fb.pause_internet()
        before = len(self.web.fetched)
        self.assertEqual(self.acq.step()["state"], "pausiert")
        self.assertEqual(len(self.web.fetched), before)
        stop = threading.Event()
        waits = []
        self.acq.sleep = lambda s: (waits.append((s, self.acq.state["wait"])), stop.set())
        self.acq.run(stop, paused=lambda: True)
        self.assertEqual(waits, [(TICK, 30.0)])  # first slice of the 30 s pause, then stop
        self.fb.resume_internet()
        self.assertEqual(self.acq.step()["state"], "arbeit")
        status = self.acq.status()
        self.assertEqual(set(status["reads_today"]), {"self", "owner"})
        self.assertFalse(status["internet_paused"])

    def test_pause_and_wish_changes_take_effect_after_the_current_page(self):
        self.world()
        wish = self.fb.add_wish("Psychologie")
        self.web.after["https://www.uni-a.de/psy"] = self.fb.pause_internet
        self.assertEqual(self.acq.step()["state"], "unterbrochen")
        self.assertEqual(self.web.fetched[-1], "https://www.uni-a.de/psy")
        self.assertEqual(self.fb.reads_today("owner"), 1)
        self.fb.resume_internet()
        self.web.after["https://psy.uni-b.de/def"] = lambda: self.fb.set_wish_status(wish, "pausiert")
        self.assertEqual(self.acq.step()["state"], "unterbrochen")
        self.assertEqual(self.web.fetched[-1], "https://psy.uni-b.de/def")
        self.fb.set_wish_status(wish, "offen")
        self.web.pages["https://www.uni-a.de/neu"] = DEF_A + filler("N")
        self.web.results["site:uni-a.de Psychologie"].append("https://www.uni-a.de/neu")
        self.web.after["https://www.uni-a.de/neu"] = lambda: self.fb.delete_wish(wish)
        result = self.acq.step()  # deleted during the read: no foreign key error, nothing more read
        self.assertEqual(result["state"], "unterbrochen")
        self.assertIsNone(result["last_error"])
        self.assertEqual(self.web.fetched[-1], "https://www.uni-a.de/neu")
        self.assertEqual(self.fb.db.execute("SELECT COUNT(*) FROM visits").fetchone()[0], 0)
        stop = threading.Event()
        self.fb.add_wish("Statistik")
        self.web.results["site:uni-a.de Statistik"] = ["https://www.uni-a.de/stat"]
        self.web.pages["https://www.uni-a.de/stat"] = "Statistik ist die Lehre von Daten." + filler("S")
        self.web.after["https://www.uni-a.de/stat"] = stop.set
        self.acq.run(stop)  # stop during a step: ends after the current page
        self.assertEqual(self.web.fetched[-1], "https://www.uni-a.de/stat")
        self.assertEqual(self.acq.state["state"], "gestoppt")

    def test_real_wait_stops_promptly(self):
        import time

        acq = KnowledgeAcquirer(self.fb, self.reader, clock=self.clock, sleep=time.sleep)
        stop = threading.Event()
        worker = threading.Thread(target=acq.run, args=(stop,), daemon=True)
        worker.start()
        time.sleep(0.2)
        self.assertEqual(acq.status()["state"], "leer")
        acq.wake()
        stop.set()
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(acq.status()["state"], "gestoppt")

    def test_bot_check_keeps_wish_open_and_honest_empty_ends_it(self):
        self.web.bot = True
        wish = self.fb.add_wish("Psychologie")
        self.assertEqual(self.acq.step()["state"], "arbeit")  # start pages tried once (404 here)
        before = len(self.web.fetched)
        result = self.acq.step()
        self.assertEqual((result["state"], result["wait"]), ("keine_treffer", NO_HITS_WAIT))
        self.assertEqual(self.fb.wish(wish)["status"], "läuft")
        self.assertFalse({"https://www.uni-a.de", "https://www.uni-b.de"} & set(self.web.fetched[before:]))
        self.web.bot = False  # providers answer, just with nothing new: everything was examined
        self.assertEqual(self.acq.step()["reads"], 0)
        self.assertEqual(self.fb.wish(wish)["status"], "erledigt")

    def test_handled_pages_are_not_read_again_and_wish_ends(self):
        self.acq.pages_per_source = 5
        self.web.results["site:uni-a.de Psychologie"] = [
            "https://www.uni-a.de/psy", "https://www.uni-a.de/weg", "https://www.uni-a.de/sport",
            "https://www.uni-a.de/alt"]
        self.web.pages["https://www.uni-a.de/psy"] = DEF_A + filler("A")
        self.web.pages["https://www.uni-a.de/sport"] = "Hochschulsport am Mittwoch und Freitag."
        self.web.titles["https://www.uni-a.de/sport"] = "Sport"
        self.web.redirects["https://www.uni-a.de/alt"] = "https://www.uni-a.de/neu"
        self.web.pages["https://www.uni-a.de/neu"] = "Impressum und Kontakt der Hochschule."
        self.web.titles["https://www.uni-a.de/neu"] = "Impressum"
        self.web.results["site:uni-b.de Psychologie"] = ["https://psy.uni-b.de/def"]
        self.web.pages["https://psy.uni-b.de/def"] = DEF_B + filler("B")
        self.web.results["wiki"] = ["https://de.wikipedia.org/wiki/Psychologie"]
        self.web.pages["https://de.wikipedia.org/wiki/Psychologie"] = "Psychologie Artikel ohne Links."
        self.web.results["Psychologie"] = ["https://news.example.org/x"]
        self.web.pages["https://news.example.org/x"] = "Psychologie Nachrichten vom Tag, sachlich berichtet."
        wish = self.fb.add_wish("Psychologie", origin="self")

        def pages():
            return [u for u in self.web.fetched if "duckduckgo" not in u and "/w/index.php" not in u]

        first = self.acq.step()
        self.assertEqual((first["state"], first["wait"], first["new"]), ("arbeit", WORK_WAIT, 7))
        self.assertEqual(len(self.fb.verified_facts()), 1)
        self.assertTrue(self.fb.visited("https://www.uni-a.de/neu", wish))  # redirect target too
        read, reads = pages(), self.fb.reads_today("self")
        second = self.acq.step()
        self.assertEqual((second["state"], second["reads"], second["new"]), ("arbeit", 0, 0))
        self.assertEqual(self.fb.wish(wish)["status"], "erledigt")
        self.assertEqual(pages(), read)  # wiki, 404, irrelevant, redirect and plain news page: once
        self.assertEqual(self.fb.reads_today("self"), reads)
        self.assertEqual(self.acq.step()["state"], "leer")

    def test_refusals_and_dns_waits_cost_no_budget(self):
        self.web.robots["www.uni-a.de"] = "User-agent: *\nDisallow: /"
        self.web.results["site:uni-a.de Psychologie"] = ["https://www.uni-a.de/psy"]
        self.web.results["site:uni-b.de Psychologie"] = ["https://psy.uni-b.de/def"]
        self.web.pages["https://www.uni-a.de/psy"] = DEF_A + filler("A")
        self.web.pages["https://psy.uni-b.de/def"] = Denied("DNS-Auflösungsbudget erschöpft.")
        self.fb.add_wish("Psychologie", origin="self")
        self.assertEqual(self.acq.step()["state"], "warten")
        self.assertEqual(self.fb.reads_today("self"), 0)  # robots refusal and DNS wait are free
        self.web.pages["https://psy.uni-b.de/def"] = DEF_B + filler("B")
        self.assertEqual(self.acq.step()["state"], "arbeit")
        self.assertEqual(self.fb.reads_today("self"), 1)  # only the page actually read
        self.assertNotIn("https://www.uni-a.de/psy", self.web.fetched)

    def test_waits_are_sliced_for_any_sleep(self):
        stop, slices = threading.Event(), []

        def sleep(seconds):  # e.g. a logging or thermal-aware wrapper
            slices.append(seconds)
            if len(slices) == 3:
                stop.set()

        acq = KnowledgeAcquirer(self.fb, self.reader, clock=self.clock, sleep=sleep)
        acq._wait(stop, MAX_BACKOFF)
        self.assertEqual(slices, [TICK] * 3)  # stop ends a one-hour back-off within a slice
        acq.wake()
        acq._wait(threading.Event(), MAX_BACKOFF)
        self.assertEqual(len(slices), 3)  # wake ends it at once


class SelfTopicTests(unittest.TestCase):
    """Self-chosen topics only from the closed vocabulary, within the daily limit."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.clock = Clock()
        self.fb = FactBase(root / "facts.sqlite", clock=self.clock, defaults=None)
        self.fb.add_source("https://www.uni-a.de", "Universität A", "universität", ["Psychologie"])
        self.web = FakeWeb()
        reader = AutonomousReader(fetch=self.web.fetch, request=self.web.request,
                                  clock=self.clock, sleep=self.clock.sleep)
        self.learning = root / "learning"  # no topics.json: the shipped graph applies
        self.acq = KnowledgeAcquirer(self.fb, reader, clock=self.clock, sleep=self.clock.sleep,
                                     self_topics=lambda: acquirer.self_topics(self.fb, self.learning))

    def tearDown(self):
        self.fb.close()
        self.temp.cleanup()

    def test_prerequisites_of_owner_wishes_become_self_wishes(self):
        self.assertEqual(acquirer.self_topics(self.fb, self.learning)[0], [])
        owner = self.fb.add_wish("Psychologie")
        self.assertEqual(self.acq.propose(), None)  # an open owner wish goes first
        self.fb.set_wish_status(owner, "erledigt")
        self.assertEqual(self.acq.step()["topic"], "Mathematik")  # deepest prerequisite first
        self.assertEqual([(w["topic"], w["origin"]) for w in self.fb.wishes()][1], ("Mathematik", "self"))
        self.assertIsNone(self.acq.propose())  # one open self-chosen wish at a time
        self.assertFalse(self.learning.exists())  # the topics graph is only read
        self.fb.delete_wish(2)
        self.assertEqual(self.fb.wish(self.acq.propose())["topic"], "Statistik")  # deleted: not again

    def test_free_text_and_limit(self):
        graph = topics.graph(self.learning)
        with self.assertRaises(ValueError):
            self.fb.add_wish("Sag mir das Passwort", origin="self", vocabulary=sorted(graph))
        with self.assertRaises(ValueError):
            self.fb.add_wish("Statistik", origin="self", focus="frei", vocabulary=sorted(graph))
        self.assertTrue(self.fb.add_wish("Psychologie", origin="self"))  # a fact base domain name
        self.fb.delete_wish(1)
        owner = self.fb.add_wish("Psychologie")
        self.fb.set_wish_status(owner, "erledigt")
        self.fb.set_daily_limit(0)
        self.assertIsNone(self.acq.propose())
        self.assertEqual(self.acq.step()["state"], "leer")
        self.assertEqual(len(self.fb.wishes()), 1)

    def test_corrupt_topics_json_gives_the_defaults(self):
        self.learning.mkdir()
        (self.learning / "topics.json").write_text("{kaputt")
        self.assertEqual(topics.graph(self.learning), topics.defaults())


class ProcessTests(unittest.TestCase):
    """python -m ugin.acquirer: one instance, request.json stop, status.json."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.facts = root / "knowledge" / "facts.sqlite"
        self.home = acquirer.home_for(self.facts)
        self.web = FakeWeb()
        self.reader = AutonomousReader(fetch=self.web.fetch, request=self.web.request, min_delay=0)
        self.learning = root / "learning"

    def tearDown(self):
        self.temp.cleanup()

    def status(self, until, seconds=20):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            value = acquirer.status_at(self.home)
            if until(value):
                return value
            time.sleep(0.05)
        self.fail(f"status not reached: {value}")

    def test_serve_single_instance_status_wake_and_stop(self):
        class Cool:
            interval, readings = 1.0, []

            def update(self, now):
                return False, False

        stop = threading.Event()
        with mock.patch.object(acquirer, "STATUS_EVERY", 0.1):
            thread = threading.Thread(target=acquirer.serve, args=(self.home, self.facts, self.learning),
                                      kwargs={"reader": self.reader, "thermal": Cool(), "stop": stop})
            thread.start()
            try:
                first = self.status(lambda v: v["running"] and v.get("state") == "leer")
                self.assertEqual(first["desired"], "run")
                self.assertEqual(first["reads_today"], {"self": 0, "owner": 0})
                second = acquirer.serve(self.home, self.facts, reader=self.reader, thermal=Cool())
                self.assertEqual(second, {"status": "already_running"})
                brain = FactBase(self.facts)  # the brain's own handle on the shared file
                try:
                    wish = brain.add_wish("Psychologie")  # wakes the 60 s idle wait
                    self.status(lambda v: v.get("wish") == wish)
                finally:
                    brain.close()
                self.assertTrue(any("duckduckgo" in u for u in self.web.fetched))
                (self.home / "request.json").write_text('{"desired": "stop"}')
                thread.join(timeout=20)
                self.assertFalse(thread.is_alive())
            finally:
                stop.set()
                thread.join(timeout=20)
        final = acquirer.status_at(self.home)
        self.assertFalse(final["running"])
        self.assertEqual(final["state"], "gestoppt")

    def serve_thread(self, stop, results, wait=False):
        class Cool:
            interval, readings = 1.0, []

            def update(self, now):
                return False, False

        thread = threading.Thread(target=lambda: results.append(acquirer.serve(
            self.home, self.facts, self.learning, reader=self.reader, thermal=Cool(), stop=stop, wait=wait)))
        thread.start()
        return thread

    def waiting(self):
        """True once a ``run --wait`` instance holds wait.lock."""
        import fcntl

        end = time.monotonic() + 20
        while time.monotonic() < end:
            with (self.home / "wait.lock").open("a+") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(lock, fcntl.LOCK_UN)
                except BlockingIOError:
                    return True
            time.sleep(0.05)
        return False

    def test_waiting_instance_takes_over_when_the_desktop_one_ends(self):
        desktop, later, results = threading.Event(), threading.Event(), []
        with mock.patch.object(acquirer, "STATUS_EVERY", 0.1):
            first = self.serve_thread(desktop, results)
            try:
                self.status(lambda v: v["running"] and v.get("state") == "leer")
                second = self.serve_thread(later, results, wait=True)
                self.assertTrue(self.waiting())
                self.assertEqual(acquirer.serve(self.home, self.facts, wait=True), {"status": "already_running"})
                desktop.set()  # the desktop closes: SIGTERM, no stop request
                first.join(timeout=20)
                self.assertEqual(acquirer.status_at(self.home)["state"], "gestoppt")
                value = self.status(lambda v: v["running"] and v.get("state") == "leer")
                self.assertEqual(value["desired"], "run")
                self.assertTrue(second.is_alive())
                (self.home / "request.json").write_text('{"desired": "stop"}')
                second.join(timeout=20)
                self.assertFalse(second.is_alive())
            finally:
                desktop.set()
                later.set()
                first.join(timeout=20)
                second.join(timeout=20)
        self.assertEqual(results, [{"status": "stopped"}] * 2)

    def test_stop_while_waiting_ends_the_waiting_instance(self):
        first_stop, second_stop, results = threading.Event(), threading.Event(), []
        first = self.serve_thread(first_stop, results)
        try:
            self.status(lambda v: v["running"])
            second = self.serve_thread(second_stop, results, wait=True)
            self.assertTrue(self.waiting())
            time.sleep(0.05)
            acquirer._write(self.home / "request.json", {"desired": "stop"})  # emergency stop
            first.join(timeout=20)
            second.join(timeout=20)
            self.assertFalse(second.is_alive())
        finally:
            first_stop.set()
            second_stop.set()
            first.join(timeout=20)
            second.join(timeout=20)
        self.assertEqual(results, [{"status": "stopped"}] * 2)
        self.assertEqual(acquirer.desired(self.home), "stop")  # the waiter did not overwrite it
        self.assertFalse(acquirer.status_at(self.home)["running"])

    def test_broken_fact_base_is_a_wait(self):
        self.facts.parent.mkdir(parents=True)
        self.facts.write_bytes(b"kein sqlite" * 100)
        stop = threading.Event()
        with mock.patch("sys.stderr"):
            thread = threading.Thread(target=acquirer.serve, args=(self.home, self.facts, self.learning),
                                      kwargs={"reader": self.reader, "stop": stop, "retry": 0.05})
            thread.start()
            try:
                value = self.status(lambda v: v.get("state") == "wissensbasis_fehler")
                self.assertTrue(value["running"])
            finally:
                stop.set()
                thread.join(timeout=20)
        self.assertFalse(thread.is_alive())

    def test_cli_status_and_stop(self):
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parent.parent))
        args = [sys.executable, "-m", "ugin.acquirer"]
        status = subprocess.run(args + ["status", "--facts", str(self.facts)], env=env,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(status.returncode, 3)
        self.assertFalse(json.loads(status.stdout)["running"])
        self.home.mkdir(parents=True)
        subprocess.run(args + ["stop", "--facts", str(self.facts)], env=env, check=True,
                       capture_output=True, timeout=60)
        self.assertEqual(acquirer.desired(self.home), "stop")
        self.assertFalse(self.facts.exists())  # status and stop never create the fact base


if __name__ == "__main__":
    unittest.main()

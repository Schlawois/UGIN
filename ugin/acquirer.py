"""Background knowledge acquisition (owner decisions 14, 15 and 16).

One step reads a bounded number of pages for the next open learning wish:
owner wishes first and without volume limit, self-chosen wishes only within the
daily limit. Limits never abort: budget, heat, provider and network problems
lead to waiting (exponential backoff up to one hour), then work continues.
Only GET reads through AutonomousReader; nothing is ever sent.

Decision 16: the brain and the learning plan run without network, so this is
the only process that reads the web: ``python -m ugin.acquirer run`` inside
the online jail, one per home (kernel flock on acquirer.lock); ``start``
(./dauerbetrieb.sh) runs it with ``--wait``, so it takes over once the
desktop's instance ends. It shares
nothing with the brain but the fact base file: the brain writes wishes,
sources and deletions there and reads facts; this process polls it (no RPC)
and publishes its state in status.json. request.json {"desired": "stop"}
(``acquirer stop``, the emergency stop) ends it; the fact base's internet
pause only pauses it. Self-chosen topics come only from a closed vocabulary:
prerequisite names of the topics graph and the fact base's domain names.
"""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from . import topics, web
from .common import Denied, atomic_write
from .knowledge import key
from .webreader import NETWORK_ERRORS, Refused, RetryLater, clean

MAX_BACKOFF = 3600.0
WORK_WAIT = 30.0  # pause between work steps: search providers are never hammered
NO_HITS_WAIT = 300.0
TICK = 1.0  # waits run in slices this long, so stop, pause and wake take effect promptly


def seconds_to_midnight(now):
    t = time.localtime(now)
    tomorrow = time.mktime((t.tm_year, t.tm_mon, t.tm_mday + 1, 0, 0, 0, 0, 0, -1))
    return max(1.0, tomorrow - now)


class KnowledgeAcquirer:
    def __init__(self, factbase, reader, clock=time.time, sleep=time.sleep, thermal=None,
                 pages_per_source=2, max_sources=4, discovery_pages=2, perspectives=2,
                 self_topics=None):
        self.facts, self.reader, self.clock, self.sleep = factbase, reader, clock, sleep
        self.thermal = thermal
        # () -> (candidates, vocabulary): names only, never free model text.
        self.self_topics = self_topics
        self.pages_per_source, self.max_sources = pages_per_source, max_sources
        self.discovery_pages, self.perspectives = discovery_pages, perspectives
        self.wake_event = threading.Event()
        self.stop_event = None  # set by run(); checked before every page
        self.backoff = 0.0
        self.state = {"state": "bereit", "wish": None, "last_error": None, "steps": 0, "wait": 0.0}

    # selection -------------------------------------------------------------
    def propose(self):
        """Without open owner wishes at most one open self-chosen wish, within the daily limit."""
        if self.self_topics is None or not self.facts.may_read("self"):
            return None
        wishes = self.facts.wishes()
        if any(w["status"] in ("offen", "läuft") for w in wishes):
            return None
        known = {w["topic_key"] for w in wishes}
        candidates, vocabulary = self.self_topics()
        for name in candidates:
            if key(name) in known:
                continue
            try:
                return self.facts.add_wish(name, origin="self", vocabulary=vocabulary)
            except ValueError:  # outside the vocabulary or deleted by the owner
                continue
        return None

    def next_wish(self):
        open_ = [w for w in self.facts.wishes() if w["status"] in ("offen", "läuft")]
        owner = [w for w in open_ if w["origin"] == "owner"]
        pool = owner or ([w for w in open_ if w["origin"] == "self"] if self.facts.may_read("self") else [])
        pool.sort(key=lambda w: (w["last_run"] is not None, w["last_run"] or 0.0, w["id"]))
        return pool[0] if pool else None

    def relevant_sources(self, wish):
        terms = {key(wish["topic"])} | ({key(wish["focus"])} if wish.get("focus") else set())
        sources = self.facts.sources()
        hits = [s for s in sources
                if any(t and (t in key(x) or key(x) in t) for t in terms for x in s["topics"])]
        return (hits or sources)[: self.max_sources]

    # one bounded unit of work ---------------------------------------------------
    def step(self):
        """Read a bounded number of pages for one wish; returns a status dict."""
        if self.facts.internet_paused():
            return self._status("pausiert", wait=60.0)
        self.propose()
        wish = self.next_wish()
        if wish is None:
            exhausted = any(w["status"] in ("offen", "läuft") and w["origin"] == "self"
                            for w in self.facts.wishes())
            if exhausted:
                return self._status("budget", wait=min(60.0, seconds_to_midnight(self.clock())))
            return self._status("leer", wait=60.0)
        origin = "owner" if wish["origin"] == "owner" else "self"
        self.facts.set_wish_status(wish["id"], "läuft")
        run = {"reads": 0, "evidence": 0, "perspectives": 0, "network": 0, "ok": 0, "new": 0, "found": 0,
               "unavailable": 0}
        topic = wish["topic"] + (" " + wish["focus"] if wish.get("focus") else "")
        try:
            self._listed(wish, topic, origin, run)
            self._discovery(wish, topic, origin, run)
            self._others(wish, topic, origin, run)
        except RetryLater as exc:
            self.facts.note_wish_run(wish["id"], run["reads"])
            return self._status("warten", wish, wait=exc.delay, error=str(exc), **run)
        except _BudgetUsed:
            self.facts.note_wish_run(wish["id"], run["reads"])
            return self._status("budget", wish, wait=min(60.0, seconds_to_midnight(self.clock())), **run)
        except _Interrupted:  # stop, internet pause, or this wish paused or deleted meanwhile
            self.facts.note_wish_run(wish["id"], run["reads"])
            return self._status("unterbrochen", wish, **run)
        self.facts.note_wish_run(wish["id"], run["reads"])
        if run["network"] and not run["ok"]:
            return self._status("netzfehler", wish, error="Netzwerk nicht erreichbar.", **run)
        if not run["new"]:
            if not run["found"] or run["unavailable"]:  # nothing found or a provider failed: try later
                return self._status("keine_treffer", wish, wait=NO_HITS_WAIT, **run)
            self.facts.set_wish_status(wish["id"], "erledigt")  # everything found was already handled
        return self._status("arbeit", wish, wait=WORK_WAIT, **run)

    def _status(self, state, wish=None, wait=0.0, error=None, **extra):
        self.state = {"state": state, "wish": wish["id"] if wish else None, "topic": wish["topic"] if wish else None,
                      "last_error": error, "steps": self.state.get("steps", 0) + 1, "wait": wait, **extra}
        return dict(self.state)

    def _check(self, wish):
        """Before every request: stop, the internet pause and the wish's own pause
        or deletion take effect after the current page, not after the step."""
        current = self.facts.wish(wish["id"])
        if ((self.stop_event is not None and self.stop_event.is_set()) or self.facts.internet_paused()
                or current is None or current["status"] != "läuft"):
            raise _Interrupted()

    def _search(self, wish, topic, run, **kw):
        self._check(wish)
        try:
            urls = [clean(u) for u in self.reader.search(topic, **kw)]
        except NETWORK_ERRORS:
            run["network"] += 1
            run["unavailable"] += 1
            return []
        except (Denied, ValueError):
            return []
        run["ok"] += 1
        run["found"] += len(urls)
        run["unavailable"] += int(getattr(self.reader, "unavailable", 0) or 0)
        return urls

    def _fresh(self, url, wish):
        """Neither stored (or owner-deleted) nor already handled for this wish."""
        return not self.facts.has_url(url) and not self.facts.visited(url, wish["id"])

    def _read(self, url, url_origin, origin, wish, run):
        """One page read; every attempt is remembered for the wish, only real reads cost budget."""
        self._check(wish)
        if not self.facts.may_read(origin):
            raise _BudgetUsed()
        run["new"] += 1
        source = None
        try:  # RetryLater (local DNS budget) passes through: nothing was read, nothing is charged
            source = self.reader.read(url, url_origin)
            outcome = "gelesen"
            run["ok"] += 1
        except Refused:  # origin, file type or robots.txt: refused before the page was requested
            self.facts.note_visit(url, wish["id"], "abgelehnt")
            return None
        except NETWORK_ERRORS:
            outcome = "netzfehler"
            run["network"] += 1
        except (Denied, ValueError, KeyError):  # e.g. HTTP 404, wrong content type
            outcome = "fehler"
        self.facts.record_read(origin)
        run["reads"] += 1
        if outcome == "netzfehler" and not run["ok"]:
            return None  # offline as a whole: the page stays fresh for when the network is back
        self.facts.note_visit(url, wish["id"], outcome)
        final = clean((source or {}).get("url") or url)
        if final != url:  # redirect: the final address counts as handled too
            self.facts.note_visit(final, wish["id"], outcome)
        return source

    def _store(self, url, source, wish, run):
        result = self.facts.add_document(url, source, wish_id=wish["id"])
        if result["kind"] == "evidence":
            run["evidence"] += 1
        elif result["kind"] == "perspective":
            run["perspectives"] += len(result["perspectives"])

    def _listed(self, wish, topic, origin, run):
        for src in self.relevant_sources(wish):
            host = src["hosts"][0] if src["hosts"] else None
            if not host:
                continue
            urls, url_origin = self._search(wish, topic, run, site=host, provider="duckduckgo"), "search_result"
            if not urls:  # fallback: same-host links from the listed start page (once per wish)
                start_url = clean(src["url"])
                self.reader.register(start_url, "source_list")
                run["found"] += 1
                start = None
                if self._fresh(start_url, wish):
                    start = self._read(start_url, "source_list", origin, wish, run)
                    if start and web.relevance(topic, start):
                        self._store(start_url, start, wish, run)
                terms = [t for t in key(topic).split() if len(t) > 3]
                urls = [clean(u) for u in (start or {}).get("links", []) if any(t in key(u) for t in terms)]
                url_origin = "link"
                run["found"] += len(urls)
            fresh = [u for u in dict.fromkeys(urls) if (self.facts.source_for(u) or {}).get("id") == src["id"]
                     and self._fresh(u, wish)]
            for url in fresh[: self.pages_per_source]:
                source = self._read(url, url_origin, origin, wish, run)
                if source and web.relevance(topic, source):
                    self._store(url, source, wish, run)

    def _discovery(self, wish, topic, origin, run):
        """Wikipedia only for discovery: follow its links to listed hosts."""
        articles = [a for a in self._search(wish, topic, run, provider="wikipedia") if self._fresh(a, wish)]
        for article in articles[: self.discovery_pages]:
            page = self._read(article, "search_result", origin, wish, run)
            if not page:
                continue
            listed = [u for u in dict.fromkeys(clean(u) for u in page.get("links", []))
                      if self.facts.source_for(u) and self._fresh(u, wish)]
            for url in listed[: self.pages_per_source]:
                source = self._read(url, "link", origin, wish, run)
                if source and web.relevance(topic, source):
                    self._store(url, source, wish, run)

    def _others(self, wish, topic, origin, run):
        """A few non-listed pages, for perspectives only."""
        urls = [u for u in self._search(wish, topic, run, provider="duckduckgo")
                if not self.facts.source_for(u) and "wikipedia.org" not in (urlsplit(u).hostname or "")
                and self._fresh(u, wish)]
        for url in urls[: self.perspectives]:
            source = self._read(url, "search_result", origin, wish, run)
            if source and web.relevance(topic, source):
                self._store(url, source, wish, run)

    # endless loop --------------------------------------------------------------
    def wake(self):
        self.wake_event.set()

    def _wait(self, stop_event, seconds):
        """Waits in TICK slices with any sleep function; stop and wake() end the wait early."""
        self.state["wait"] = seconds
        left = float(seconds)
        while left > 0 and not stop_event.is_set() and not self.wake_event.is_set():
            part = min(left, TICK)
            if self.sleep is time.sleep:
                began = time.monotonic()
                stop_event.wait(part)
                left -= time.monotonic() - began
            else:
                self.sleep(part)
                left -= part
        self.wake_event.clear()

    def hot(self):
        if self.thermal is None:
            return False
        paused, _ = self.thermal.update(time.monotonic())
        return paused

    def run(self, stop_event, paused=lambda: False):
        """Loops until stop_event; pauses, waits and backs off, never raises."""
        self.stop_event = stop_event
        while not stop_event.is_set():
            try:
                if paused() or self.facts.internet_paused():
                    self._status("pausiert", wait=30.0)
                    self._wait(stop_event, 30.0)
                    continue
                if self.hot():
                    wait = float(getattr(self.thermal, "interval", 30.0) or 30.0)
                    self._status("warm", wait=wait, readings=list(getattr(self.thermal, "readings", [])))
                    self._wait(stop_event, wait)
                    continue
                result = self.step()
            except Exception as exc:  # never abort the endless loop
                result = self._status("netzfehler", error=f"{type(exc).__name__}: {exc}")
            if result["state"] == "netzfehler":
                self.backoff = min(MAX_BACKOFF, self.backoff * 2 if self.backoff else 30.0)
                self.state["wait"] = self.backoff
                self._wait(stop_event, self.backoff)
                continue
            self.backoff = 0.0
            if result.get("wait"):
                self._wait(stop_event, result["wait"])
        self.stop_event = None
        self._status("gestoppt")

    def status(self):
        out = dict(self.state)
        out.update({
            "reads_today": {"self": self.facts.reads_today("self"), "owner": self.facts.reads_today("owner")},
            "daily_limit": self.facts.daily_limit(),
            "internet_paused": self.facts.internet_paused(),
            "backoff": self.backoff,
        })
        return out


class _BudgetUsed(Exception):
    pass


class _Interrupted(Exception):
    pass


# the process ---------------------------------------------------------------------
STATUS_EVERY = 5.0


def home_for(facts_path):
    """The acquirer's home beside the fact base's folder (UGIN_HOME/acquirer)."""
    return Path(facts_path).parent.parent / "acquirer"


def learning_home():
    from .jail import data_home

    return Path(os.environ.get("UGIN_LEARNING_HOME") or data_home() / "learning")


def self_topics(facts, home):
    """Closed vocabulary: prerequisites (deepest first) of the owner's wishes in
    the topics graph; the vocabulary also holds every graph node."""
    graph = topics.graph(home)
    nodes = sorted(set(graph) | {n for items in graph.values() for n in items})
    candidates = []
    for wish in facts.wishes():
        name = next((n for n in nodes if key(n) == wish["topic_key"]), None)
        if wish["origin"] == "owner" and name:
            candidates += [p for p in topics.order(graph, name) if p not in candidates]
    return candidates, nodes


def _write(path, value):
    atomic_write(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())


def desired(home):
    """The owner's wish; an unreadable file (half written by the emergency stop) is stop."""
    try:
        return json.loads((Path(home) / "request.json").read_text())["desired"]
    except FileNotFoundError:
        return "run"
    except (OSError, ValueError, KeyError, TypeError):
        return "stop"


def running(home):
    path = Path(home) / "acquirer.lock"
    if not path.exists():
        return False
    with path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(lock, fcntl.LOCK_UN)
        return False


def status_at(home):
    """For the brain: alive (flock) and the last published state."""
    try:
        published = json.loads((Path(home) / "status.json").read_text())
    except (OSError, ValueError):
        published = {}
    return {"running": running(home), "desired": desired(home),
            **(published if isinstance(published, dict) else {})}


def _stop_since(home, since):
    """An owner stop (acquirer stop, emergency stop) written at or after ``since``."""
    try:
        return desired(home) == "stop" and (Path(home) / "request.json").stat().st_mtime >= since
    except OSError:
        return False


def _take_over(lock, home, stop):
    """``run --wait``: wait for a running instance (e.g. the desktop's, which
    ends with it) and take over; one waiter per home (wait.lock). A stop
    requested meanwhile ends the waiting instead."""
    since = time.time()
    while not stop.is_set():
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return not _stop_since(home, since)
        except BlockingIOError:
            pass
        if _stop_since(home, since):
            return False
        stop.wait(1.0)
    return False


def _control(acq, facts, home, stop):
    """Owner stop via request.json, published status, prompt start on new wishes."""
    seen, last = None, 0.0
    while True:
        if desired(home) == "stop":
            stop.set()
        try:
            mark = (facts.internet_paused(), tuple((w["id"], w["status"]) for w in facts.wishes()))
            if seen is not None and mark != seen:
                acq.wake()
            seen = mark
            if stop.is_set() or time.monotonic() - last >= STATUS_EVERY:
                _write(home / "status.json", {**acq.status(), "updated": time.time(), "pid": os.getpid()})
                last = time.monotonic()
        except Exception as exc:  # a locked or broken fact base: try again
            print(f"Status nicht geschrieben: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if stop.wait(1.0):
            return


def serve(home, facts_path, learning=None, reader=None, thermal=None, stop=None, retry=60.0, wait=False):
    """The endless process; returns only on stop. Errors and limits are waits."""
    from .flowlock import exclusive

    home = Path(home)
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    stop = stop or threading.Event()
    with (home / "wait.lock").open("a+") as waiting, (home / "acquirer.lock").open("a+") as lock:
        try:
            exclusive(waiting if wait else lock)
        except OSError:
            return {"status": "already_running"}
        if wait and not _take_over(lock, home, stop):
            return {"status": "stopped"}
        return _serve(home, facts_path, learning, reader, thermal, stop, retry)


def _serve(home, facts_path, learning, reader, thermal, stop, retry):
    from .factbase import FactBase
    from .resourceguard import ThermalGuard
    from .webreader import AutonomousReader

    _write(home / "request.json", {"desired": "run"})  # starting is the owner's wish
    while not stop.is_set():
        try:
            facts = FactBase(facts_path)
        except Exception as exc:
            print(f"Wissensbasis nicht lesbar: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            _write(home / "status.json", {"state": "wissensbasis_fehler", "last_error": str(exc)[:300],
                                          "updated": time.time(), "pid": os.getpid()})
            stop.wait(retry)
            if desired(home) == "stop":
                stop.set()
            continue
        try:
            acq = KnowledgeAcquirer(
                facts, reader or AutonomousReader(), thermal=thermal or ThermalGuard(),
                self_topics=lambda: self_topics(facts, learning or learning_home()))
            control = threading.Thread(target=_control, args=(acq, facts, home, stop), daemon=True)
            control.start()
            acq.run(stop)
            control.join(timeout=10)
            _write(home / "status.json", {**acq.status(), "updated": time.time(), "pid": os.getpid()})
        finally:
            facts.close()
    return {"status": "stopped"}


def start(facts):
    """For ./dauerbetrieb.sh: ``run --wait`` in the online jail with the portal
    secrets (UGINDATA/web), USD state and browser profiles hidden, as in the demo. This
    process stays bwrap's parent: --die-with-parent would end the jail with the shell."""
    from . import jail
    from .appui import browser_folders

    data = jail.data_home()
    child = subprocess.Popen(
        jail.prefix("online", hidden=jail.guarded(data / "state") + [data / "web"] + browser_folders())
        + [sys.executable, "-m", "ugin.acquirer", "run", "--wait", "--facts", str(facts)])
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: child.terminate())
    return child.wait()


def main():
    from .factbase import default_path

    parser = argparse.ArgumentParser(description="UGIN Wissenserwerb aus dem Internet (nur Lesen)")
    parser.add_argument("action", choices=("run", "start", "status", "stop"))
    parser.add_argument("--wait", action="store_true",
                        help="run: eine laufende Instanz abwarten und dann übernehmen")
    parser.add_argument("--facts", default=None, help="Wissensbasis (Standard: UGIN_HOME/knowledge/facts.sqlite)")
    args = parser.parse_args()
    facts = Path(args.facts or default_path()).resolve()
    home = home_for(facts)
    if args.action == "run":
        stop = threading.Event()
        for number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(number, lambda *_: stop.set())
        result = serve(home, facts, stop=stop, wait=args.wait)
        print(json.dumps(result, ensure_ascii=False))
        return
    if args.action == "start":
        sys.exit(start(facts))
    if args.action == "stop":
        if home.is_dir():
            _write(home / "request.json", {"desired": "stop"})
        print(json.dumps({"status": "stop_requested"}))
        return
    value = status_at(home)
    print(json.dumps(value, indent=2, ensure_ascii=False))
    sys.exit(0 if value["running"] else 3)  # like systemctl: 3 = not running


if __name__ == "__main__":
    main()

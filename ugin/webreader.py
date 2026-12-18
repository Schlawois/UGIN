"""Autonomous public-web reader (owner decision 14): read only, never a command.

URL-origin invariant: a URL is readable only if it came from the owner's message,
the owner's source list, a search result produced by this reader, or a link on a
page this reader has read. Model-generated text is never a URL source, so the
model cannot append secrets to URLs (the guarantee of research_capabilities.py,
re-established without tickets). Search queries are built only from topic text
and refused when they look like secrets (decision 7). GET only, robots.txt is
honoured, one read at a time with a per-host delay, no program downloads.
"""

import http.client
import re
import threading
import time
from collections import OrderedDict
from urllib.parse import parse_qs, urldefrag, urlencode, urlsplit
from urllib.robotparser import RobotFileParser

from . import web
from .common import Denied

ORIGINS = ("owner", "source_list", "search_result", "link")
TRUSTED = ("owner", "source_list")  # registered by the caller, never from page or model text
BINARY = (".exe", ".msi", ".sh", ".apk", ".dmg", ".zip", ".bat", ".ps1", ".deb", ".rpm", ".pkg", ".jar")
AGENT = "UGIN-Research"
ROBOTS_TTL = 24 * 3600
MAX_QUERY = 200
SECRET = [
    re.compile(r"\d{8,}"),
    re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,}", re.I),
    re.compile(r"(?i)\b(?:api[_-]?key|key|token|secret|passw(?:or)?d|passwort)\s*[=:]"),
    re.compile(r"(?i)passw(?:or)?d|passwort"),
]
BOT_CHECK = re.compile(
    r"anomaly|bots use duckduckgo|unusual traffic|captcha|are you a robot|verify you are human", re.I
)
NETWORK_ERRORS = (OSError, http.client.HTTPException)


class RetryLater(Exception):
    """Transient local budget (e.g. DNS slots): wait and try again, never abort."""

    def __init__(self, message, delay=5.0):
        super().__init__(message)
        self.delay = delay


class Refused(Denied):
    """Refused before the page was requested (origin, file type, robots.txt): costs no read."""


class ProviderUnavailable(Exception):
    """Search provider answered with a bot check or nothing usable; never solved."""


def clean(url):
    return urldefrag(url.strip())[0] if isinstance(url, str) else ""


def is_binary(url):
    return urlsplit(url).path.lower().endswith(BINARY)


def search_query(topic, site=None):
    """Query text only from topic (and a listed host); refuses secret-looking text."""
    query = " ".join(str(topic).split())
    if site:
        if not re.fullmatch(r"[a-z0-9.-]+\.[a-z0-9-]+", site or ""):
            raise Denied("Ungültiger Host für site:-Suche.")
        query = f"site:{site} {query}"
    if not query or len(query) > MAX_QUERY:
        raise Denied(f"Suchanfrage leer oder länger als {MAX_QUERY} Zeichen.")
    if any(rx.search(query) for rx in SECRET):
        raise Denied("Suchanfrage sieht nach Geheimnis aus und wird nicht gesendet.")
    return query


class AutonomousReader:
    def __init__(self, fetch=web.fetch, request=web.request, clock=time.monotonic, sleep=time.sleep,
                 min_delay=1.5, max_known=20000):
        self.fetch, self.request, self.clock, self.sleep = fetch, request, clock, sleep
        self.min_delay, self.max_known = min_delay, max_known
        self.lock = threading.Lock()  # one network read at a time
        self.registry_lock = threading.Lock()
        self.known: OrderedDict = OrderedDict()  # url -> set of origins
        self.robots: dict = {}  # host -> (fetched_at, parser or None)
        self.last: dict = {}  # host -> clock() after last request
        self.reads, self.last_errors, self.unavailable = 0, [], 0

    # URL-origin registry -----------------------------------------------------
    def _remember(self, url, origin):
        url = clean(url)
        if not url.startswith("https://"):
            return
        with self.registry_lock:
            self.known.setdefault(url, set()).add(origin)
            self.known.move_to_end(url)
            while len(self.known) > self.max_known:
                self.known.popitem(last=False)

    def register(self, url, origin):
        """Trusted callers only: URLs from the owner's message or the source list."""
        if origin not in TRUSTED:
            raise ValueError("Nur owner- oder source_list-Adressen können registriert werden.")
        self._remember(url, origin)

    def owner_urls(self, message):
        """Register and return the https URLs written by the owner in a chat message."""
        urls = [u.rstrip(".,;:!?)]}>\"'") for u in re.findall(r"https://[^\s<>\"']+", str(message))]
        for u in urls:
            self.register(u, "owner")
        return [clean(u) for u in urls]

    def allowed(self, url, origin):
        with self.registry_lock:
            return origin in self.known.get(clean(url), ())

    # network ---------------------------------------------------------------
    def _get(self, url, fn):
        host = (urlsplit(url).hostname or "").lower()
        wait = self.last.get(host, float("-inf")) + self.min_delay - self.clock()
        if wait > 0:
            self.sleep(wait)
        try:
            return fn(url)
        except Denied as exc:
            if "DNS-Auflösungsbudget" in str(exc):
                raise RetryLater("DNS-Budget belegt; später erneut lesen.") from exc
            raise
        finally:
            self.last[host] = self.clock()

    def _robots_allow(self, url):
        host = (urlsplit(url).hostname or "").lower()
        cached = self.robots.get(host)
        if cached is None or self.clock() - cached[0] > ROBOTS_TTL:
            parser = None
            try:
                result = self._get(f"https://{host}/robots.txt", self.request)
                parser = RobotFileParser()
                parser.parse(bytes(result["body"][:262144]).decode("utf-8", "replace").splitlines())
                self.robots[host] = (self.clock(), parser)
            except RetryLater:
                raise
            except NETWORK_ERRORS:
                return True  # unreachable: allow this read, but do not cache the guess
            except (Denied, ValueError, KeyError, TypeError):
                self.robots[host] = (self.clock(), None)  # missing or unreadable robots.txt: allow
            cached = self.robots.get(host)
        return cached is None or cached[1] is None or cached[1].can_fetch(AGENT, url)

    def read(self, url, origin):
        """GET one page whose URL origin is registered; returns web.extract's dict."""
        if origin not in ORIGINS:
            raise ValueError("Unbekannte URL-Herkunft.")
        url = clean(url)
        if not self.allowed(url, origin):
            raise Refused("URL-Herkunft nicht belegt (nur Besitzer, Quellenliste, Suchtreffer, gelesene Links).")
        if is_binary(url):
            raise Refused("Programm- und Archivdateien werden nicht geladen (USD-Freigabe nötig).")
        with self.lock:
            if not self._robots_allow(url):
                raise Refused("robots.txt verbietet das Lesen dieser Seite.")
            source = self._get(url, self.fetch)
            self.reads += 1
        for link in source.get("links", []):
            self._remember(link, "link")
        return source

    # search (discovery only; results are no evidence) ------------------------
    def search(self, topic, site=None, provider=None):
        providers = [provider] if provider else (["duckduckgo"] if site else ["duckduckgo", "wikipedia"])
        results, errors, network, unavailable = [], [], 0, 0
        for name in providers:
            if name not in ("duckduckgo", "wikipedia"):
                raise ValueError("Unbekannter Suchanbieter.")
            query = search_query(topic, site if name == "duckduckgo" else None)
            try:
                with self.lock:
                    found = getattr(self, "_" + name)(query, site)
            except RetryLater:
                raise
            except ProviderUnavailable:
                errors.append(f"{name}: Anbieter nicht verfügbar (Bot-Prüfung wird nicht gelöst).")
                unavailable += 1
                continue
            except NETWORK_ERRORS:
                network += 1
                unavailable += 1
                errors.append(f"{name}: nicht erreichbar.")
                continue
            except (Denied, ValueError, KeyError) as exc:
                errors.append(f"{name}: {exc}")
                continue
            results += [u for u in found if u not in results]
        self.last_errors, self.unavailable = errors, unavailable
        if not results and network == len(providers):
            raise ConnectionError("Suchanbieter nicht erreichbar.")
        for url in results:
            self._remember(url, "search_result")
        return results

    def _duckduckgo(self, query, site):
        source = self._get("https://html.duckduckgo.com/html/?" + urlencode({"q": query}), self.fetch)
        if BOT_CHECK.search(source.get("title", "") + " " + source.get("text", "")[:3000]):
            raise ProviderUnavailable("Bot-Prüfung")
        out = []
        for u in source.get("links", []):
            candidate = clean(parse_qs(urlsplit(u).query).get("uddg", [u])[0])
            host = (urlsplit(candidate).hostname or "").lower()
            if not candidate.startswith("https://") or "duckduckgo.com" in host or is_binary(candidate):
                continue
            if site and host != site and not host.endswith("." + site):
                continue
            if candidate not in out:
                out.append(candidate)
        return out[:10]

    def _wikipedia(self, query, site=None):
        source = self._get("https://de.wikipedia.org/w/index.php?" + urlencode({"search": query}), self.fetch)
        out = []
        final = clean(source.get("url", ""))
        if urlsplit(final).path.startswith("/wiki/") and ":" not in urlsplit(final).path[6:]:
            out.append(final)  # exact title match redirects straight to the article
        for u in source.get("links", []):
            p = urlsplit(clean(u))
            if (p.hostname or "").endswith("wikipedia.org") and p.path.startswith("/wiki/") \
                    and ":" not in p.path[6:] and not p.query and clean(u) not in out:
                out.append(clean(u))
        return out[:6]

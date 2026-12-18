import unittest
from urllib.parse import parse_qs, quote, urlsplit

from ugin.common import Denied
from ugin.webreader import AutonomousReader, Refused, RetryLater, search_query


class FakeNet:
    """No network: pages by URL, robots.txt by host, recorded calls."""

    def __init__(self, pages=None, robots=None):
        self.pages, self.robots = pages or {}, robots or {}
        self.fetched, self.requested = [], []
        self.now, self.slept = 100.0, []

    def fetch(self, url):
        self.fetched.append(url)
        page = self.pages.get(url)
        if isinstance(page, Exception):
            raise page
        if page is None:
            raise Denied("Quelle antwortet mit HTTP 404.")
        return {"url": url, "title": page.get("title", ""), "text": page.get("text", ""),
                "links": page.get("links", []), "content_hash": url}

    def request(self, *args, **kwargs):
        self.requested.append((args, kwargs))
        host = urlsplit(args[0]).hostname
        body = self.robots.get(host)
        if isinstance(body, Exception):
            raise body
        if body is None:
            raise Denied("Quelle antwortet mit HTTP 404.")
        return {"url": args[0], "status": 200, "content_type": "text/plain", "body": body.encode()}

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(round(seconds, 3))
        self.now += seconds

    def reader(self):
        return AutonomousReader(fetch=self.fetch, request=self.request, clock=self.clock, sleep=self.sleep)


def ddg(*targets):
    return {"title": "Ergebnisse", "text": "Treffer",
            "links": ["https://duckduckgo.com/l/?uddg=" + quote(t, safe="") for t in targets]
            + ["https://duckduckgo.com/settings", "/relativ"]}


class WebReaderTests(unittest.TestCase):
    def test_url_origin_invariant(self):
        net = FakeNet({"https://www.uni-a.de/start": {"links": ["https://www.uni-a.de/psy#oben"]},
                       "https://www.uni-a.de/psy": {"text": "Psychologie"}})
        reader = net.reader()
        model_text = "Lies https://evil.example/?secret=123 bitte"
        for origin in ("owner", "link", "search_result", "source_list"):
            with self.assertRaises(Denied):
                reader.read("https://www.uni-a.de/start", origin)
        with self.assertRaises(Denied):
            reader.read("https://evil.example/?secret=123", "owner")
        self.assertEqual(net.fetched, [])
        with self.assertRaises(ValueError):
            reader.register("https://www.uni-a.de/psy", "link")
        with self.assertRaises(ValueError):
            reader.read("https://www.uni-a.de/start", "model")
        self.assertEqual(reader.owner_urls("Quelle: https://www.uni-a.de/start, danke."),
                         ["https://www.uni-a.de/start"])
        reader.read("https://www.uni-a.de/start", "owner")
        self.assertTrue(reader.allowed("https://www.uni-a.de/psy", "link"))
        self.assertFalse(reader.allowed("https://www.uni-a.de/psy", "owner"))
        self.assertEqual(reader.read("https://www.uni-a.de/psy", "link")["text"], "Psychologie")
        self.assertFalse(reader.allowed(model_text.split()[1], "link"))

    def test_binary_urls_refused(self):
        net = FakeNet()
        reader = net.reader()
        for url in ("https://x.example/setup.EXE", "https://x.example/a/tool.sh", "https://x.example/p.zip",
                    "https://x.example/app.apk", "https://x.example/i.msi", "https://x.example/r.jar"):
            reader.register(url, "owner")
            with self.assertRaises(Denied):
                reader.read(url, "owner")
        self.assertEqual((net.fetched, net.requested), ([], []))

    def test_robots_respected_cached_and_errors_allow(self):
        net = FakeNet({"https://a.example/privat/x": {}, "https://a.example/offen": {"text": "ok"},
                       "https://b.example/x": {"text": "b"}, "https://c.example/x": {"text": "c"}},
                      robots={"a.example": "User-agent: *\nDisallow: /privat/\n",
                              "c.example": OSError("offline")})
        reader = net.reader()
        for url in net.pages:
            reader.register(url, "owner")
        with self.assertRaises(Denied):
            reader.read("https://a.example/privat/x", "owner")
        self.assertEqual(reader.read("https://a.example/offen", "owner")["text"], "ok")
        self.assertEqual(reader.read("https://b.example/x", "owner")["text"], "b")  # 404 robots: allow
        self.assertEqual(reader.read("https://c.example/x", "owner")["text"], "c")  # unreachable: allow
        hosts = [urlsplit(a[0]).hostname for a, _ in net.requested]
        self.assertEqual(hosts, ["a.example", "b.example", "c.example"])
        self.assertTrue(all(len(a) == 1 and not k for a, k in net.requested))  # plain GET, no body
        self.assertNotIn("https://a.example/privat/x", net.fetched)

    def test_per_host_delay(self):
        net = FakeNet({"https://a.example/1": {}, "https://a.example/2": {}, "https://b.example/1": {}},
                      robots={"a.example": "", "b.example": ""})
        reader = net.reader()
        for url in net.pages:
            reader.register(url, "owner")
        reader.read("https://a.example/1", "owner")
        net.slept.clear()
        reader.read("https://a.example/2", "owner")
        self.assertEqual(net.slept, [1.5])
        net.slept.clear()
        reader.read("https://b.example/1", "owner")
        self.assertEqual(net.slept, [1.5])  # robots.txt then the page on the same new host

    def test_dns_budget_is_retry_not_failure(self):
        net = FakeNet({"https://a.example/1": Denied("DNS-Auflösungsbudget erschöpft.")}, robots={"a.example": ""})
        reader = net.reader()
        reader.register("https://a.example/1", "owner")
        with self.assertRaises(RetryLater):
            reader.read("https://a.example/1", "owner")

    def test_search_results_and_query_rules(self):
        q = "https://html.duckduckgo.com/html/?q=site%3Auni-a.de+Psychologie"
        net = FakeNet({q: ddg("https://www.uni-a.de/psy", "https://other.example/x", "https://uni-a.de/a.exe")},
                      robots={"www.uni-a.de": ""})
        net.pages["https://www.uni-a.de/psy"] = {"text": "x"}
        reader = net.reader()
        self.assertEqual(reader.search("Psychologie", site="uni-a.de"), ["https://www.uni-a.de/psy"])
        self.assertTrue(reader.allowed("https://www.uni-a.de/psy", "search_result"))
        self.assertFalse(reader.allowed("https://other.example/x", "search_result"))
        reader.read("https://www.uni-a.de/psy", "search_result")
        for bad in ("Konto 1234567890", "mail an a.b@example.org", "DE89 3704 0044 0532 0130 00",
                    "token=abc", "mein Passwort", "x" * 201, "   "):
            with self.assertRaises(Denied):
                search_query(bad)
        with self.assertRaises(Denied):
            search_query("Psychologie", site="evil/path")
        self.assertEqual(search_query(" Psychologie  heute "), "Psychologie heute")

    def test_bot_check_is_provider_unavailable_and_network_error_raises(self):
        q = "https://html.duckduckgo.com/html/?q=Psychologie"
        wiki = "https://de.wikipedia.org/w/index.php?search=Psychologie"
        net = FakeNet({q: {"title": "DuckDuckGo", "text": "Unfortunately, bots use DuckDuckGo too. Select all squares.",
                           "links": ["https://duckduckgo.com/l/?uddg=https%3A%2F%2Fx.example%2F"]},
                       wiki: {"links": ["https://de.wikipedia.org/wiki/Psychologie",
                                        "https://de.wikipedia.org/wiki/Spezial:Suche",
                                        "https://de.wikipedia.org/w/index.php?title=X&action=edit"]}})
        reader = net.reader()
        self.assertEqual(reader.search("Psychologie"), ["https://de.wikipedia.org/wiki/Psychologie"])
        self.assertIn("Bot-Prüfung", reader.last_errors[0])
        self.assertFalse(reader.allowed("https://x.example/", "search_result"))
        offline = FakeNet({q: OSError("offline"), wiki: OSError("offline")}).reader()
        with self.assertRaises(OSError):
            offline.search("Psychologie")
        busy = FakeNet({q: Denied("DNS-Auflösungsbudget erschöpft.")}).reader()
        with self.assertRaises(RetryLater):
            busy.search("Psychologie")
        parsed = parse_qs(urlsplit(q).query)
        self.assertEqual(parsed, {"q": ["Psychologie"]})

    def test_pre_network_refusals_and_unavailable_count(self):
        net = FakeNet({"https://www.uni-a.de/psy": {"text": "Psychologie"}},
                      robots={"www.uni-a.de": "User-agent: *\nDisallow: /"})
        reader = net.reader()
        with self.assertRaises(Refused):
            reader.read("https://unbekannt.example/x", "owner")
        reader.register("https://www.uni-a.de/setup.exe", "owner")
        with self.assertRaises(Refused):
            reader.read("https://www.uni-a.de/setup.exe", "owner")
        reader.register("https://www.uni-a.de/psy", "owner")
        with self.assertRaises(Refused):
            reader.read("https://www.uni-a.de/psy", "owner")
        self.assertEqual(net.fetched, [])  # the page itself was never requested
        q = "https://html.duckduckgo.com/html/?q=Psychologie"
        bot = FakeNet({q: {"title": "DuckDuckGo", "text": "Unfortunately, bots use DuckDuckGo too."}}).reader()
        self.assertEqual(bot.search("Psychologie", provider="duckduckgo"), [])
        self.assertEqual(bot.unavailable, 1)
        ok = FakeNet({q: ddg("https://x.example/a")}).reader()
        self.assertEqual(ok.search("Psychologie", provider="duckduckgo"), ["https://x.example/a"])
        self.assertEqual(ok.unavailable, 0)


if __name__ == "__main__":
    unittest.main()

"""Öffentlicher HTTPS-Reader: DNS-Pinning, Redirect-Prüfung, Größenlimits.

Keine JavaScript-/PDF-Ausführung, keine Cookies, keine Logins. Suchtreffer sind keine Belege.
"""

import hashlib
import http.client
import ipaddress
import queue
import re
import socket
import ssl
import threading
import time
import zlib
from html.parser import HTMLParser
from urllib.parse import urlencode, urljoin, urlsplit

from .common import Denied

MAX_BODY = 512 * 1024
_dns_slots = threading.BoundedSemaphore(2)


def bounded_resolve(host):
    if not _dns_slots.acquire(blocking=False):
        raise Denied("DNS-Auflösungsbudget erschöpft.")
    result: queue.Queue[tuple] = queue.Queue(maxsize=1)

    def run():
        try:
            result.put((socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM), None))
        except OSError as exc:
            result.put((None, exc))
        finally:
            _dns_slots.release()

    threading.Thread(target=run, daemon=True).start()
    try:
        value, error = result.get(timeout=3)
    except queue.Empty as exc:
        raise Denied("DNS-Zeitlimit erreicht.") from exc
    if error:
        raise error
    return value


def validate_url(url, resolver=None):
    if not isinstance(url, str) or len(url) > 4096 or any(ord(c) < 33 for c in url):
        raise Denied("Ungültige URL.")
    p = urlsplit(url)
    if p.scheme != "https" or not p.hostname or p.username or p.password or p.fragment:
        raise Denied(
            "Nur öffentliche HTTPS-Adressen ohne Zugangsdaten oder Fragment erlaubt."
        )
    if p.port not in (None, 443):
        raise Denied("Nur HTTPS-Port 443 erlaubt.")
    host = p.hostname.encode("idna").decode("ascii")
    infos = (
        resolver(host, 443, type=socket.SOCK_STREAM)
        if resolver
        else bounded_resolve(host)
    )
    addresses = list(dict.fromkeys(info[4][0] for info in infos))
    if not addresses or len(addresses) > 32:
        raise Denied("Ungültige DNS-Antwort.")
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if not ip.is_global or getattr(ip, "ipv4_mapped", None) or ip.is_multicast:
            raise Denied("Private, lokale oder spezielle Netzwerkziele sind gesperrt.")
        if ip.version == 6 and (
            ip.sixtofour or ip.teredo
            # NAT64 (RFC 6052 / 8215) can translate into private IPv4 networks.
            or ip in ipaddress.ip_network("64:ff9b::/96")
            or ip in ipaddress.ip_network("64:ff9b:1::/48")
        ):
            raise Denied("IPv6-Übergangsadressen sind gesperrt.")
    return host, addresses, p


class PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host, address):
        self.context = ssl.create_default_context()
        super().__init__(host, timeout=8, context=self.context)
        self.address = address

    def connect(self):
        raw = socket.create_connection((self.address, 443), self.timeout)
        try:
            self.sock = self.context.wrap_socket(raw, server_hostname=self.host)
        except Exception:
            raw.close()
            raise


def request(url, method="GET", body=None, max_body=MAX_BODY):
    start = time.monotonic()
    for _ in range(4):
        host, addresses, p = validate_url(url)
        conn = PinnedHTTPS(host, addresses[0])
        try:
            path = p.path or "/"
            if p.query:
                path += "?" + p.query
            headers = {"User-Agent": "UGIN-Research/0.1", "Accept-Encoding": "identity"}
            if body is not None:
                headers["Content-Type"] = "application/json; charset=utf-8"
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            if response.status in (301, 302, 303, 307, 308):
                if method != "GET":
                    raise Denied("Weiterleitung bei ausgehenden Daten verweigert.")
                location = response.getheader("Location")
                if not location:
                    raise Denied("Ungültige Weiterleitung.")
                url = urljoin(url, location)
                continue
            if not 200 <= response.status < 300:
                raise Denied(f"Quelle antwortet mit HTTP {response.status}.")
            encoding = response.getheader("Content-Encoding", "identity").lower()
            if encoding not in ("identity", "gzip"):
                raise Denied("Diese Antwortkompression wird nicht unterstützt.")
            length = response.getheader("Content-Length")
            if length and int(length) > max_body:
                raise Denied("Antwort zu groß.")
            chunks, size = [], 0
            while True:
                if time.monotonic() - start > 15:
                    raise Denied("Zeitlimit beim Abruf erreicht.")
                chunk = response.read(min(8192, max_body + 1 - size))
                if not chunk:
                    break
                chunks.append(chunk)
                size += len(chunk)
                if size > max_body:
                    raise Denied("Antwort zu groß.")
            payload = b"".join(chunks)
            if encoding == "gzip":
                try:
                    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    payload = decoder.decompress(payload, max_body + 1)
                    if (
                        len(payload) > max_body
                        or not decoder.eof
                        or decoder.unused_data
                    ):
                        raise Denied(
                            "Komprimierte Antwort überschreitet Limit oder ist ungültig."
                        )
                except zlib.error as exc:
                    raise Denied("Ungültige gzip-Antwort.") from exc
            return {
                "url": url,
                "status": response.status,
                "content_type": response.getheader("Content-Type", ""),
                "body": payload,
            }
        finally:
            conn.close()
    raise Denied("Zu viele Weiterleitungen.")


class Reader(HTMLParser):
    SKIP = {
        "script",
        "style",
        "nav",
        "footer",
        "header",
        "aside",
        "noscript",
        "form",
        "svg",
        "template",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = []
        self.parts, self.title, self.links = [], [], []
        self.in_title = False
        self.publication = None
        self.publisher = None

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if self.skip:
            if tag in self.SKIP:
                self.skip.append(tag)
            return
        if tag in self.SKIP:
            self.skip.append(tag)
            return
        if tag == "title":
            self.in_title = True
        if tag in ("p", "h1", "h2", "h3", "tr", "br", "li", "section", "article"):
            self.parts.append("\n")
        if tag in ("td", "th"):
            self.parts.append(" | ")
        if tag == "meta":
            name = (d.get("property") or d.get("name") or "").lower()
            if name in ("article:published_time", "date", "datepublished"):
                self.publication = d.get("content")
            if name in ("og:site_name", "publisher"):
                self.publisher = d.get("content")
        if tag == "a" and d.get("href"):
            self.links.append(d["href"])

    def handle_endtag(self, tag):
        if self.skip:
            if tag == self.skip[-1]:
                self.skip.pop()
            return
        if tag == "title":
            self.in_title = False

    def handle_data(self, text):
        if self.skip:
            return
        if self.in_title:
            self.title.append(text)
        else:
            self.parts.append(text)


def extract(raw, content_type, url):
    if "html" not in content_type and "text/plain" not in content_type:
        raise Denied("Reader unterstützt HTML und Klartext; kein PDF oder JavaScript.")
    charset = re.search(r'charset=["\']?([\w-]+)', content_type, re.I)
    meta = re.search(rb'charset=["\']?([\w-]+)', raw[:2048], re.I)
    encoding = (
        charset.group(1) if charset else (meta.group(1).decode() if meta else "utf-8")
    )
    try:
        html = raw.decode(encoding, errors="replace")
    except LookupError:
        html = raw.decode("utf-8", errors="replace")
    reader = Reader()
    reader.feed(html)
    text = re.sub(r"[ \t]+", " ", "".join(reader.parts))
    text = re.sub(r"\n\s*\n+", "\n", text).strip()
    return {
        "url": url,
        "title": "".join(reader.title).strip(),
        "text": text[:28000],
        "publisher": reader.publisher or urlsplit(url).hostname,
        "published": reader.publication,
        "retrieved": time.time(),
        "content_hash": hashlib.sha256(text.encode()).hexdigest(),
        "links": [urljoin(url, link) for link in reader.links[:60]],
        "status": "ungeprüft",
        "limits": "Kein JavaScript/PDF; Auszug ist kein Wahrheitsnachweis.",
    }


def fetch(url):
    result = request(url)
    return extract(result["body"], result["content_type"], result["url"])


def relevance(question, source):
    stop = {
        "wie",
        "was",
        "wer",
        "ist",
        "der",
        "die",
        "das",
        "ein",
        "eine",
        "und",
        "funktioniert",
        "aktuell",
        "bitte",
        "erkläre",
        "recherche",
    }
    terms = {
        w for w in re.findall(r"\w+", question.lower()) if len(w) > 2 and w not in stop
    }
    body = (source.get("title", "") + " " + source["text"]).lower()
    matches = {term for term in terms if term in body}
    return bool(terms) and len(matches) / len(terms) >= 0.5


class Research:
    """Austauschbare Provider; Ergebnisse werden immer separat gelesen."""

    def __init__(self, reader=fetch, providers=None):
        self.reader = reader
        self.providers = providers or [self.wikipedia, self.duckduckgo]

    def wikipedia(self, query):
        source = self.reader(
            "https://de.wikipedia.org/w/index.php?" + urlencode({"search": query})
        )
        return [
            u
            for u in source["links"]
            if "/wiki/" in u and ":" not in urlsplit(u).path.replace("/wiki/", "")
        ][:6]

    def duckduckgo(self, query):
        from urllib.parse import parse_qs

        source = self.reader(
            "https://html.duckduckgo.com/html/?" + urlencode({"q": query})
        )
        links = []
        for u in source["links"]:
            query_values = parse_qs(urlsplit(u).query)
            candidate = query_values.get("uddg", [u])[0]
            if (
                candidate.startswith("https://")
                and "duckduckgo.com" not in (urlsplit(candidate).hostname or "")
            ):
                links.append(candidate)
        return links[:6]

    def run(self, question, urls=None):
        errors, accepted, seen = [], [], set()
        candidates = list(urls or [])
        for provider in [None] if urls else self.providers:
            if provider:
                try:
                    candidates = provider(question)
                except (OSError, ValueError, Denied, http.client.HTTPException):
                    errors.append("Suchanbieter nicht erreichbar oder nicht lesbar.")
                    continue
            for url in candidates[:6]:
                try:
                    source = self.reader(url)
                    if source["content_hash"] in seen:
                        continue
                    seen.add(source["content_hash"])
                    if not relevance(question, source):
                        errors.append("Thematisch unpassende Quelle verworfen.")
                        continue
                    source["status"] = "quellenbasiert"
                    source["excerpt"] = self.excerpt(question, source["text"])
                    accepted.append(source)
                    if len(accepted) >= 3:
                        break
                except (OSError, ValueError, Denied, http.client.HTTPException):
                    errors.append("Einzelne Quelle nicht erreichbar oder nicht lesbar.")
            if accepted:
                break
        return {
            "sources": accepted,
            "errors": errors,
            "assessment": "Gelesene Auszüge; keine automatische Wahrheits- oder Unabhängigkeitsgarantie. Widersprüche müssen geprüft werden.",
        }

    @staticmethod
    def excerpt(question, text):
        terms = set(re.findall(r"\w{4,}", question.lower()))
        lines = re.split(r"(?<=[.!?])\s+|\n", text)
        ranked = sorted(
            enumerate(lines),
            key=lambda p: sum(t in p[1].lower() for t in terms),
            reverse=True,
        )
        selected = sorted(ranked[:3])
        return " ".join(line for _, line in selected)[:1000]

"""Geschützter Besitzerkanal für öffentliche Recherche ohne verdeckte Uploads.

Nur originaler sichtbarer Rechercheauftrag und tatsächlich gelesene öffentliche
Links erweitern das Ticket. Modellcode kann keine beliebigen Geheimnisse an
URLs anhängen. Entwicklung mit gleicher UID bleibt ausdrücklich ungeschützt.
"""

import secrets
import time
from urllib.parse import urlencode

from .common import Denied


def is_research_message(text):
    lower = text.strip().lower()
    return lower.startswith(("recherche:", "quelle:")) or (
        "bundeskanzler" in lower and ("wer" in lower or "aktuell" in lower)
    )


class ResearchCapabilities:
    def __init__(self):
        self.tickets = {}

    def create(self, text):
        if (
            not isinstance(text, str)
            or not 1 <= len(text) <= 5000
            or not is_research_message(text)
        ):
            raise Denied("Kein expliziter öffentlicher Rechercheauftrag.")
        now = time.monotonic()
        self.tickets = {k: v for k, v in self.tickets.items() if v["expires"] > now}
        if len(self.tickets) >= 8:
            raise Denied("Zu viele offene Rechercheaufträge.")
        if text.strip().lower().startswith("quelle:"):
            pieces = text.split(":", 1)[1].split("|", 1)
            if len(pieces) != 2:
                raise Denied("Quelle benötigt URL und öffentliche Frage.")
            allowed = {pieces[0].strip()}
        else:
            query = (
                text.split(":", 1)[1].strip()
                if text.strip().lower().startswith("recherche:")
                else "Bundeskanzler Deutschland aktuell"
            )
            if not query or len(query) > 500:
                raise Denied("Öffentliche Suchanfrage zu lang oder leer.")
            allowed = {
                "https://de.wikipedia.org/w/index.php?" + urlencode({"search": query}),
                "https://html.duckduckgo.com/html/?" + urlencode({"q": query}),
            }
        ticket = secrets.token_hex(20)
        self.tickets[ticket] = {"expires": now + 180, "reads": 0, "allowed": allowed}
        return ticket

    def authorize(self, ticket, url):
        if not isinstance(ticket, str) or ticket not in self.tickets:
            raise Denied("Unabhängiges Besitzer-Rechercheticket fehlt.")
        state = self.tickets[ticket]
        if time.monotonic() >= state["expires"] or state["reads"] >= 16:
            raise Denied("Rechercheauftrag abgelaufen oder Lesebudget ausgeschöpft.")
        if url not in state["allowed"]:
            raise Denied(
                "URL gehört nicht zum sichtbaren Besitzerauftrag oder zu gelesenen Quelllinks."
            )
        state["reads"] += 1

    def add_links(self, ticket, source):
        from urllib.parse import parse_qs, urlsplit

        state = self.tickets[ticket]
        urls = list(source.get("links", [])) + [source["url"]]
        for url in urls:
            if len(state["allowed"]) >= 200:
                break
            if not isinstance(url, str) or len(url) > 4096:
                continue
            if urlsplit(url).scheme == "https":
                state["allowed"].add(url)
                # DuckDuckGo-HTML enthält weiterleitende öffentliche Treffer.
                if urlsplit(url).hostname in ("duckduckgo.com", "html.duckduckgo.com"):
                    for target in parse_qs(urlsplit(url).query).get("uddg", []):
                        if target.startswith("https://") and len(target) <= 4096:
                            state["allowed"].add(target)

    def close(self, ticket):
        if isinstance(ticket, str):
            self.tickets.pop(ticket, None)

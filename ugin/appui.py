"""UGIN's one interface for PC, phone and tablet (docs/OBERFLAECHE-031.md).

The page, the plain-language view of the status and the allowed calls are
shared by the owner portal (webportal, after password and code) and by
LocalUI, the loopback server that ./start.sh opens in the browser. The page
only reads UGIN's status and answer texts, so it needs nothing from the brain
that v0.26 does not have.
"""

import fcntl
import hashlib
import hmac
import html
import http.server
import importlib.util
import json
import os
import re
import secrets
import subprocess
import threading
import time
import webbrowser
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import __version__
from .common import Denied, atomic_write, rpc
from .netguard import GuardedHandler, GuardedServer, deadline
from .research_capabilities import is_research_message

DOMAINS = ("Mathematik", "Physik", "Programmierung", "Sprache", "Logik", "Forschung")
MAX_MESSAGE, MAX_BODY, BODY_SECONDS = 16000, 128 * 1024, 30
SECURITY_HEADERS = (
    ("Cache-Control", "no-store"),
    ("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; form-action 'self'"),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
)


# ------------------------------------------------------------------ status in plain words


def continuous_headline(run):
    from .continuous import SLOT_NAMES, STATES

    line = "Dauerbetrieb · " + STATES.get(run["effective"], run["effective"])
    if run.get("slot"):
        line += " · gerade " + SLOT_NAMES.get(run["slot"], run["slot"])
        learning = run.get("learning") or {}
        if run["slot"] == "learning" and learning:
            line += f" (Runde {learning.get('rounds_done', '?')}/{learning.get('rounds_planned', '?')})"
    model = (run.get("learning") or {}).get("model") or {}
    if model.get("layers"):
        line += f" · Modell: {model['layers']} Schichten"
    return line


ACTIVE = {**dict.fromkeys(("running", "resting", "thermal_wait", "ram_wait"), "running"), **dict.fromkeys(("paused", "pausing", "stalled"), "paused")}


def driving(status):
    """What trains now: the continuous run, or the curriculum started on its own while the run is off; the older learner without both."""
    run, supervisor = status.get("continuous") or {}, status.get("supervisor") or {}
    if not run and not supervisor:
        return status.get("learning") or {}
    off = run.get("effective") in (None, "stopped", "error")
    # "running": its files may still say "paused" after a power cut, though nothing runs any more.
    return supervisor if off and (not run or supervisor.get("running")) else run


def learning_mode(status):
    """Which training button shows the current mode: running, paused or stopped."""
    trainer = driving(status)
    if status.get("continuous") or status.get("supervisor") or "effective" in trainer:
        return ACTIVE.get(trainer.get("effective"), "stopped") if trainer.get("running", True) else "stopped"
    state = trainer.get("state")  # a brain that does not say more
    if state == "paused":
        return "paused"
    return "stopped" if state in (None, "idle", "stopped", "error") else "running"


TITLES = {"running": "UGIN lernt gerade", "paused": "UGIN macht Pause", "stopped": "UGIN lernt gerade nicht"}
WAITING = {"thermal_wait": "Es wartet kurz, der PC ist zu warm.", "ram_wait": "Es wartet, gerade ist zu wenig Speicher frei.",
           "resting": "Kurze Pause zwischen zwei Abschnitten.", "pausing": "Es beendet noch den laufenden Schritt.",
           "stopping": "Es beendet noch den laufenden Schritt.", "stalled": "Es kam zuletzt nicht weiter. Mit „Weiterlernen“ versucht es noch eine Runde.",
           "error": "Beim Lernen gab es einen Fehler. Er steht unter Mehr bei Technik."}
LABS = {"running": "Das Weltlabor läuft.", "switch_learning": "Das Schaltlabor läuft.",
        "checking_transfer": "UGIN prüft gerade, ob es mit dem Laborergebnis besser wird."}


def lab_view(lab):
    """Which lab runs (its button stops it) and how the last check of a lab result ended."""
    state = str(lab.get("state") or "")
    active = (state if state in LABS else "running") if lab.get("busy") or state in LABS else None
    transfer = lab.get("transfer") or {}
    text = LABS.get(active, "")
    # The report of the last finished check stays stored for good; it is about "the last result" only right after that check.
    if state == "transferred":
        text = "Das letzte Laborergebnis wurde übernommen."
    elif state == "transfer_rejected":
        text = f"Das letzte Laborergebnis wurde nicht übernommen. {str(transfer.get('reason') or '')[:300]}".strip()
    error = str(lab.get("error") or "")[:300]
    if "No such file" in error and "candidate.json" in error:
        error = "Es gibt noch kein Laborergebnis. Starte zuerst das Weltlabor."
    return {"active": active, "text": text, "error": error}


def view(status, safety=None, sticks=None, extra=()):
    """What the page shows, in the owner's words; every field may be missing. ``extra``: more rows for "Technik"."""
    run = driving(status)
    plan = run.get("learning") or status.get("supervisor") or {}
    mode = learning_mode(status)
    detail = WAITING.get(run.get("effective"), "")
    improving = run.get("slot") == "selfimprove"
    if not detail and mode == "running":
        detail = "Es verbessert gerade sich selbst." if improving else "Es übt seine Fächer."
        if not improving and type(plan.get("rounds_done")) is int and type(plan.get("rounds_planned")) is int:
            detail += f" Runde {plan['rounds_done']} von {plan['rounds_planned']}."
    elif not detail:
        detail = "Es macht genau dort weiter, wo es aufgehört hat."
    for part in (status.get("continuous") or {}, plan, run):
        if part.get("error") and part.get("effective") in (None, "error"):  # the state file also keeps errors that are over
            extra = [*extra, ["Fehler beim Lernen", str(part["error"])[:300]]]
            break
    suggestion = status.get("suggestion") or {}
    offered = suggestion.get("status") == "vorgeschlagen"
    exact = re.search(r"(\d+) von (\d+) exakt richtig", suggestion.get("reason", ""))
    if exact:
        reason = f"In der letzten Prüfung waren dort {exact[1]} von {exact[2]} Antworten genau richtig."
    else:
        reason = str(suggestion.get("reason", ""))
        if "verlust" in reason:  # the old learner's measured loss
            reason = "Dort ist es gerade am schwächsten."
    experts = plan.get("experts") or {}
    safety = safety or status.get("safety") or {}
    note = str(safety.get("mode") or safety.get("reason") or "")[:300]
    if note.startswith("ENTWICKLUNG"):
        note = "Schnellstart: Alle Dienste laufen unter deinem Benutzerkonto. Getrennte Konten gibt es nur mit der Systeminstallation."
    fine = all(safety.get(k) for k in ("usd", "suu", "integrity"))
    temperature = status.get("temperature")
    resource = status.get("resource") or {}

    def yes(value):
        return "ja" if value else "nein"

    return {
        "learning": {"mode": mode, "title": TITLES[mode], "text": detail, "domain": None if improving else plan.get("expert_subject")},
        "suggestion": {"open": offered, "domain": suggestion.get("domain") if offered else None, "reason": reason},
        "domains": [[d, f"{experts[d][0]} von {experts[d][1]} Übungsrunden übernommen" if d in experts else "übt mit dem ganzen Netz"]
                    for d in DOMAINS],
        "safety": {
            "fine": fine,
            "title": "Alles in Ordnung" if fine else "Der Schutz ist gerade nicht vollständig",
            "rows": [["Schutzdienst erreichbar", yes(safety.get("usd")), bool(safety.get("usd"))],
                     ["Zweite, unabhängige Prüfung läuft", yes(safety.get("suu")), bool(safety.get("suu"))],
                     ["Programm unverändert", yes(safety.get("integrity")), bool(safety.get("integrity"))],
                     ["Dienste laufen unter eigenen Benutzerkonten", yes(safety.get("os_boundary")), None],
                     ["Darf sein eigenes Netz umbauen", yes(safety.get("autonomous_structure")), None],
                     ["Offene Anträge", str(safety.get("pending_approvals", "unbekannt")), None]],
            "note": note},
        "lab": lab_view(status.get("worldlab") or {}),
        # Does UGIN still take a "ja" for its last question, and does it work on an answer? None: an older brain does not say.
        "waits": status.get("chat_waits"), "busy": status.get("chat_busy"),
        "tech": [["Temperatur", "kein Sensor" if temperature is None else f"{temperature:.0f} °C"],
                 ["Speicher, höchster Stand", f"{resource.get('max_rss_mb', '?')} MB".replace(".", ",")],
                 ["Rechenzeit seit dem Start", f"{resource.get('cpu_seconds', '?')} s".replace(".", ",")], *extra],
        "sticks": sticks,
    }


# ------------------------------------------------------------------ the version, checked


def version(root=None, own=None):
    """(label, sentence): the program's own number, checked against the tags of its git folder.

    A finished version has its tag v0.NN on exactly this state. Without git or
    tags (a download) only the program's own number is known."""
    root = Path(root or Path(__file__).resolve().parent.parent)
    own = "v" + ".".join((own or __version__).split(".")[:2])

    def git(*args):
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=10)
        return done.stdout.strip() if done.returncode == 0 else ""

    try:
        # A download unpacked inside someone else's repository must not show that one's tags.
        tag = git("describe", "--tags", "--match", "v[0-9]*", "--abbrev=0") if git("rev-parse", "--show-toplevel") == str(root.resolve()) else ""
        exact = bool(tag) and git("describe", "--tags", "--match", "v[0-9]*", "--exact-match") == tag and not git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.TimeoutExpired):
        tag = ""
    if not tag:
        return own, own
    if exact:
        return tag, f"{tag}, fertige Version"

    def number(text):
        return tuple(int(n) for n in re.findall(r"\d+", text))

    if number(own) > number(tag):
        return own, f"{own}, in Arbeit (letzte fertige: {tag})"
    return tag + "+", f"{tag} mit späteren Änderungen"  # the program's number was not raised: never claim the finished version


# ------------------------------------------------------------------ an answer in its parts

try:
    from .rechnen import EINHEITEN, VIELFACHE
except ImportError:  # v0.26 has no worker, so no answer with a calculation to decorate either
    EINHEITEN, VIELFACHE = {}, {}

NUMBER = r"[1-9]\d{0,2}(?:\.\d{3})+(?!\d)(?:,\d+)?|\d+(?:[.,]\d+)?"  # 2.400 is two thousand, 3.20 and 0.250 are decimals (rechnen.lies_zahl)
WORD = r"[^\W\d_]+[²³]?"
SIGN = "|".join(sorted({re.escape(sign) for *_, sign in EINHEITEN.values()} | {"€", "%"}, key=len, reverse=True))
AMOUNT = re.compile(rf"({NUMBER})(\s?(?:{SIGN})(?!\w))?")
OPERATORS = {"*": "×", "/": "÷", "-": "−", "mal": "×", "geteilt durch": "÷", "durch": "÷", "plus": "+", "minus": "−"}
NO_THING = {"mal", "plus", "minus", "prozent", "durch", "geteilt", "uhr", "und", "von", "je", "zu", "zusammen", "zuzüglich", "abzüglich", "bitte", "danke"}
REPLY = re.compile(r"\s*(?:ja|jo|jep|jap|nein|nee|ne|nö)\b", re.I)
MOVED_ON = "Inzwischen ging das Gespräch woanders weiter. Lies es kurz und antworte dann neu."


def is_reply(text):
    """A "ja" or "nein" to UGIN's question in any short form the chat takes ("ja bitte", "jo", "ja, mach das")."""
    return bool(REPLY.match(text)) and len(text.split()) <= 4 and not re.search(r"\d", text)


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _thousands(number):
    return re.fullmatch(r"[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?", number)


def _value(number):
    return Decimal((number.replace(".", "") if _thousands(number) else number).replace(",", "."))


def is_calculation(expression):
    """Only numbers with their units, signs and brackets; "Zeilen in x.txt zählen" is none."""
    if len(expression) > 300:  # nothing for the big line, and the search below gets slow
        return False
    rest = re.sub(r"[-+*/()]|\b(?:von|mal|plus|minus|geteilt|durch)\b", "", AMOUNT.sub("", expression))
    return not rest.strip() and bool(re.search(r"\d.*(?:[-+*/]|%\s*(?=[\d(])|\b(?:von|mal|plus|minus|durch)\b).*\d", expression))


def equation(expression, result, question=""):
    """"3 * 3,2 €" and "9,60 €" as "3 Brötchen × 3,20 € = 9,60 €": numbers as the
    owner wrote them, with the thing counted where the question leaves no doubt."""
    said, order = [], [_value(m[1]) for m in AMOUNT.finditer(expression)]
    for match in re.finditer(rf"({NUMBER})(?:\s*({WORD}))?", question):
        word = match[2] or ""
        if word.lower() in VIELFACHE:
            continue  # "3 Millionen" is another number
        thing = word[:1].isupper() and not word.isupper() and len(word) > 2 and word.lower() not in NO_THING and word.lower() not in EINHEITEN
        said.append((_value(match[1]), match[1] if _thousands(match[1]) else match[1].replace(".", ","), word if thing else ""))
    # Exactly the numbers of the question, in its order: the 2 of "die Hälfte" and the 100 of "Prozent" are UGIN's own, no "2 Hunde" said before.
    in_order = [value for value, *_ in said] == order and not re.search(r"prozent|hälfte|drittel|viertel", question, re.I)
    names = {}
    for value in set(order):
        here = [(text, thing) for v, text, thing in said if v == value]
        sure = in_order and (len({thing for _, thing in here}) == 1 or " / " not in expression)
        names[value] = here if sure else [(here[0][0], "")] * order.count(value) if len({text for text, _ in here}) == 1 else []

    def number(match):
        text, unit = match[1], match[2] or ""
        if names[_value(text)]:
            text, thing = names[_value(text)].pop(0)
            unit = unit or (thing and " " + thing)
        elif unit.strip() == "€" and re.search(r",\d$", text):
            text += "0"
        return text + unit

    shown = re.sub(r"(?<= )(?:[-*/]|geteilt durch|durch|mal|plus|minus)(?= )", lambda m: OPERATORS[m[0]], AMOUNT.sub(number, expression))
    return f"{shown} = {result}"


def readable(line):
    """The exact tool's "10 / 4 = 5/2" as "10 ÷ 4 = 2,5"; a fraction without an end keeps its exact form."""
    match = re.fullmatch(r"(.+) = (-?\d+)/([1-9]\d*)", line)
    if match:
        exact = Fraction(int(match[2]), int(match[3]))
        digits = next((n for n in range(16) if (exact * 10**n).denominator == 1), None)
        if digits is not None:  # exactly this many decimals, nothing rounded
            whole = f"{abs(exact * 10**digits).numerator:0{digits + 1}d}"
            line = f"{match[1]} = {'-' if exact < 0 else ''}{f'{whole[:-digits]},{whole[-digits:]}' if digits else whole}"
        elif Fraction(1, 1000) <= abs(exact) < 10**12:
            about = f"{float(exact):.2f}" if abs(exact) >= 1 else f"{float(exact):.3g}"
            line += f" (etwa {about.replace('.', ',')})"
    line = re.sub(r"(.*) = ([a-zA-Z] = )", r"\1, also \2", line)  # "2*x = 3 = x = 3/2" of a solved equation; the last one, for "3 = x = x = 3"
    line = re.sub(r"\s*\*\*\s*", "^", line)
    return re.sub(r"\s*\*\s*", " × ", line.replace(" / ", " ÷ ").replace(" - ", " − "))


REMARK = re.compile(r"(?:Verstanden|Geprüft|Annahme|Zerlegung): |Ugin-Box · |Mit „ja“ mache ich es so: |Ob ich dich richtig verstehe, weiß ich nicht sicher|"
                    r"Ergebnis des exakten Rechenwerkzeugs|\(Die Vorgeschichte dazu merke ich mir")
OFFER = re.compile(r"Soll ich (?:stattdessen )?im Internet nach „")
NEWS = re.compile(r"\n\nInzwischen geklärt: L\d+ (?:(?!\nVerstanden: )[\s\S])*\Z")  # an answer in it may have several lines
# UGIN's questions without a line "Mit „ja“ mache ich es so" (chat.py). They end the answer; the same words inside a shown file ask nothing.
QUESTION = re.compile(r"(?:Sag „ja“|Mit „ja“ lösche ich es|oder einfach „ja“)\.\s*\Z|\ADas verstehe ich nicht sicher als Ja, ")


def split_remarks(lines):
    """(answer, UGIN's own remarks at its end). A shown file may hold such lines too: only the last block counts."""
    end = next((i for i in range(len(lines) - 1, 0, -1)  # these two may go on over several lines
                if lines[i].startswith("Weg: ") and lines[i - 1].startswith("Ugin-Box · ")
                or lines[i].startswith("Mit „ja“ mache ich es so: ")), len(lines))
    if any(line.startswith("Verstanden: ") for line in lines[end + 1:]):
        end = len(lines)  # that was in the file: UGIN's own report always comes last
    start = end
    while start > 1 and (REMARK.match(lines[start - 1]) or not lines[start - 1].strip()):
        start -= 1
        if lines[start].startswith("Ob ich dich richtig verstehe"):
            break  # above it stands the result or the file
    report = max((i for i in range(start, end) if lines[i].startswith("Verstanden: ")), default=start)
    if report > start and not lines[report - 1].startswith("Ob ich dich"):
        start = report
    return lines[:start], lines[start:]


def parts(text, question=""):
    """An answer as the page shows it: the result, how it came about, the subject,
    and what a "ja" would do. Unknown lines stay ordinary text; nothing is dropped
    except what the page says in its own way (the whole calculation, the Ja/Nein card)."""
    shown, notes, domain = [], [], None
    plan, meant, expression = "", False, None
    news = NEWS.search(text)  # stands below any answer
    whole = text[:news.start()] if news else text
    lines = whole.split("\n")
    offer =[lines.pop()] if len(lines) > 1 and OFFER.match(lines[-1]) else []  # below the report of a search that found nothing
    lines, remarks = split_remarks(lines)
    head = lines.pop(0) if len(lines) > 1 and lines[0].startswith("Gut, ich mache: ") else ""
    steps = re.split(r"(?m)^Schritt (\d+) von \d+: (.*)\n", "\n".join(lines))
    several = any(re.match(r"Verstanden: \d+ Aufträge nacheinander", r) for r in remarks) and not steps[0].strip()
    if several and len(steps) > 1:  # each step is an answer of its own
        for number, order, answer in zip(steps[1::3], steps[2::3], steps[3::3]):
            step = parts(answer.strip(), order)
            shown += [["note", f"Schritt {number}: {order}"], *step["shown"], *([["note", "\n".join(step["notes"])]] if step["notes"] else [])]
            domain = domain or step["domain"]
        lines = []
    if len(lines) > 1 and (match := re.fullmatch(r"So verstehe ich die Aufgabe: (.+?)\.?", lines[0])):
        expression, lines = match[1], lines[1:]
    for i, line in enumerate(remarks):
        box = re.match(r"Ugin-Box · (.+?) · Sicherheit (\d+) %", line)
        understood = line.removeprefix("Verstanden: ").removesuffix("; Auftrag aus der Nachricht gelöst")
        way = re.fullmatch(r"Weg: Ausdruck (.+?)(?:; Vorrang: .*)?", line)
        if line.startswith("Mit „ja“ mache ich es so: "):
            plan = "\n".join([line.removeprefix("Mit „ja“ mache ich es so: "), *remarks[i + 1:]]).strip()
            break
        if line.startswith("Ob ich dich richtig verstehe"):
            meant = True
        elif line == "Verstanden: Ergebnis vorgeschlagen, noch nicht bestätigt":
            pass  # the card says so
        elif line.startswith("Verstanden: ") and is_calculation(understood):
            expression = understood
        elif way and is_calculation(way[1]):
            expression = way[1]
        elif line.startswith("Geprüft: auf einem zweiten Weg nachgerechnet"):
            notes.append("Auf einem zweiten Weg nachgerechnet")
        elif box:
            notes.append(f"{box[1]}, zu {box[2]} % sicher")
            domain = box[1] if box[1] in DOMAINS else domain
        elif line.strip():
            notes.append(line)
    own = False  # an answer of UGIN's own small model
    for piece in re.split(r"(```[^\n]*\n[\s\S]*?```)", "\n".join(lines + offer)):
        if code := re.fullmatch(r"```[^\n]*\n([\s\S]*)```", piece):
            shown.append(["code", code[1]])
            continue
        kept = []
        for line in piece.split("\n"):
            if line.startswith("Ungeprüfte neuronale Ausgabe"):
                expert = re.search(r"eigenen Modells \((.+?), beantwortet vom (Fach-Experte|Kern)", line)
                mark = f"Ungeprüft, vom eigenen Modell ({expert[1]}, {expert[2]})" if expert else "Ungeprüft, vom kleinen eigenen Modell"
                own, domain = True, expert[1] if expert and expert[1] in DOMAINS else domain
                if shown or "".join(kept).strip():  # checked knowledge stands above: the mark must stay between it and the model's words
                    shown += [["text", "\n".join(kept).strip()]] if "".join(kept).strip() else []
                    shown.append(["note", mark + ":"])
                    kept = []
                else:
                    notes.append(mark)
            else:
                kept.append(line)
        if "".join(kept).strip():
            shown.append(["text", "\n".join(kept).strip()])
    only = shown[0][1] if len(shown) == 1 and shown[0][0] == "text" else ""
    if expression and is_calculation(expression) and re.fullmatch(r"[−-]?\d[^\n]{0,60}", only):
        percent = " %" if "Annahme: das Ergebnis sind Prozent" in notes else ""
        shown, head = [["big", equation(expression, only + percent, question)]], ""  # head: the order, now part of the calculation
        domain = domain or "Mathematik"
    else:
        if expression:
            notes.insert(0, "So verstanden: " + expression)
        if " = " in only and any(n.startswith("Ergebnis des exakten Rechenwerkzeugs") for n in notes):
            only, domain = readable(only), domain or "Mathematik"
            shown = [["text", only]]
        if only and notes and len(only) < 32 and "\n" not in only and not only.endswith("!") and not own:
            shown = [["big", only]]
    if head:
        shown.insert(0, ["text", head])
    if news:
        shown.append(["note", news[0].strip().replace("\n\n", "\n")])
    asks = bool(plan or meant or QUESTION.search(whole))
    said = re.search(r"\bSoll (?:ich |„)", whole)  # the text itself is the question
    title = "Meinst du das so?" if meant else "" if said else "Soll ich das machen?"
    return {"id": fingerprint(text), "raw": text, "shown": shown, "notes": notes, "domain": domain,
            "ask": {"title": title, "plan": "" if meant or said else plan} if asks else None}


# ------------------------------------------------------------------ allowed calls


class Api:
    """The page's calls. ``brain(op, params)`` reaches the brain; ``health()``
    the independent safety status; ``research(text)`` returns a ticket for a
    research order the owner typed (only on the owner's own PC)."""

    ACTIONS = {"learning.start": "", "learning.pause": "", "learning.stop": "",  # their effect is what "Lernen" shows
               "worldlab.start": "Das Weltlabor läuft jetzt.", "switchlab.start": "Das Schaltlabor läuft jetzt.",
               "worldlab.stop": "Das Labor hält an.", "worldlab.transfer": "Die Prüfung läuft. Das Ergebnis steht dann unter Labore."}

    def __init__(self, brain, health=None, research=None, sticks=None, extra=None, max_message=MAX_MESSAGE):
        self.brain, self.health, self.research = brain, health, research
        self.sticks, self.extra, self.max_message = sticks, extra, max_message
        self.version = version()  # checked once, when UGIN starts
        self.lock = threading.Lock()
        self.seen, self.seen_at, self.safety, self.safety_at = None, 0.0, None, 0.0
        self.changes = 0

    # All open pages share one look at UGIN: the safety service allows 40 requests a minute for everything together.
    VIEW_SECONDS, SAFETY_SECONDS = 4.5, 15

    def look(self):
        with self.lock:
            now = time.monotonic()
            if self.seen is None or now - self.seen_at > self.VIEW_SECONDS:
                if self.health and (self.safety is None or now - self.safety_at > self.SAFETY_SECONDS):
                    try:
                        self.safety, self.safety_at = self.health(), now
                    except (OSError, Denied):
                        self.safety = None
                safety = self.safety if self.safety or not self.health else {"reason": "Der unabhängige Schutzdienst antwortet nicht."}
                extra = [["Version", self.version[1]], *(self.extra() if self.extra else ())]
                changes = self.changes
                try:
                    last = self.last()  # before the status: "waits" must never be older than the answer it is about
                except (OSError, Denied):  # the training state is shown even while the brain does not run
                    last = ""
                value = view(self.brain("status"), safety, self.sticks() if self.sticks else None, extra) | {"last": last}
                if changes != self.changes:
                    return value  # something was changed meanwhile: the next page looks again
                self.seen, self.seen_at = value, now
            return self.seen

    def fresh(self):
        self.changes += 1
        self.seen = None

    @staticmethod
    def ending(messages):
        """How the conversation ends ("" while no answer does); with all messages before it, for the same answer may come again and again."""
        return fingerprint(json.dumps(messages, ensure_ascii=False)) if messages and messages[-1][0] != "user" else ""

    def last(self):
        """Another device may have gone on: then this is not what the page shows."""
        return self.ending(self.brain("chat.history"))

    @staticmethod
    def parts(text, question=""):
        try:
            return parts(text, question)
        except Exception:  # one odd text must never lock the whole conversation: then it is shown as it is
            return {"id": fingerprint(text), "raw": text, "shown": [["text", text]], "notes": [], "domain": None, "ask": None}

    def history(self):
        """[role, text, parts of an answer]; an answer is read together with its question."""
        result, question, messages = [], "", self.brain("chat.history")
        for role, text in messages:
            if role == "user":
                question = question if is_reply(text) else text
            result.append([role, text, None if role == "user" else self.parts(text, question)])
        if self.ending(messages):
            result[-1][2]["id"] = self.ending(messages)
        return result

    def get(self, path, query):
        if path == "/api/view":
            return self.look()
        if path == "/api/history":
            return self.history()
        if path == "/api/job":
            job = self.brain("chat.job", {"job": query.get("id", "")[:64]})
            if job["status"] != "done":
                return {"status": job["status"]}
            self.fresh()
            answer = str(job["answer"])
            known = (part for role, text, part in reversed(self.history()) if role != "user" and text == answer)
            return {"status": "done", "answer": next(known, None) or self.parts(answer)}
        if path == "/api/diagnostics":
            return self.brain("diagnostics")
        return None

    def post(self, path, data):
        if path == "/api/message":
            text = data.get("text")
            if not isinstance(text, str) or not 1 <= len(text.strip()) <= self.max_message:
                raise Denied(f"Eine Nachricht hat 1 bis {self.max_message} Zeichen.")
            # A "ja" counts only for the question it was given to, not for a newer one asked on another device.
            moved = data.get("answers", "") != self.last()
            if moved and is_reply(text):
                raise Denied(MOVED_ON)
            params = {"message": text}
            if not self.research and text.strip().lower().startswith(("recherche:", "quelle:")):  # it would be refused, with a wrong reason
                raise Denied("„Recherche:“ und „Quelle:“ gehen nur auf der Seite am PC.")
            if self.research and is_research_message(text):
                params["research_ticket"] = self.research(text)
            return {"job": self.brain("chat.submit", params)["job"], "moved": moved}
        op = data.get("op")
        try:
            if path == "/api/action" and isinstance(op, str) and op in self.ACTIONS:
                done = self.brain(op) or {}
                if done.get("status") == "budget_exhausted":
                    return {"message": "Alle geplanten Lernrunden sind fertig. Mehr Runden gibt es am PC mit ./train.sh extend --rounds 10."}
                return {"message": self.ACTIONS[op]}
            if path == "/api/suggestion" and type(data.get("accept")) is bool:
                params = {"accept": data["accept"]}
                if data.get("domain") in DOMAINS:
                    params["domain"] = data["domain"]
                done = self.brain("suggestion.decide", params) or {}
                said = done.get("message") or {"abgelehnt": "Gut, der Vorschlag ist abgelehnt.", "angenommen": "Gut, der Vorschlag ist angenommen."}.get(done.get("status"), "")
                # The old window has a button of that name, this page has another one.
                return {"message": str(said).replace("„Dauertraining starten“ drücken", "unter Lernen auf „Weiterlernen“ drücken")}
        finally:
            self.fresh()  # afterwards: a look taken meanwhile still shows the old state
        return None


# ------------------------------------------------------------------ the page

CSS = """
:root{--bg:#eef3f0;--surface:#fbfdfc;--sunken:#e2eae6;--fg:#14211c;--muted:#54665f;--line:#cbd8d2;--accent:#0d6b58;--on-accent:#fff;
--accent-soft:#d3e9e2;--wait:#8a5200;--wait-soft:#fbe9cd;--ok:#1c7a43;--bad:#a3271b;color-scheme:light dark;
--safe-l:max(16px,env(safe-area-inset-left,0px));--safe-r:max(16px,env(safe-area-inset-right,0px))}
@media (prefers-color-scheme:dark){:root{--bg:#111815;--surface:#1a2320;--sunken:#0c1210;--fg:#e6eeea;--muted:#9db0a8;--line:#2e3b36;
--accent:#78c6ad;--on-accent:#0c1a16;--accent-soft:#213f37;--wait:#f0bb6b;--wait-soft:#3a2c14;--ok:#83d3a2;--bad:#ff9d90}}
*{box-sizing:border-box}[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 "Ubuntu","Cantarell","Segoe UI",system-ui,sans-serif}
button,textarea,input{font:inherit;color:inherit}button{cursor:pointer}button:disabled{opacity:.55;cursor:default}
:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
h1,h2,p,ul{margin:0}h1{font-size:1.5rem;line-height:1.2;text-wrap:balance}h2{font-size:1rem}
.muted{color:var(--muted)}.small{font-size:.875rem}.good,.ok{color:var(--ok);font-weight:700}.bad,.error{color:var(--bad);font-weight:700}
.btn,main.page button{border:1px solid var(--line);background:var(--surface);border-radius:99px;padding:10px 22px;min-height:44px;font-weight:700}
.btn:hover{border-color:var(--fg)}.btn.first,main.page button{background:var(--accent);border-color:var(--accent);color:var(--on-accent)}
.row{display:flex;flex-wrap:wrap;gap:10px}.row form{margin:0}

body.app{height:100vh;height:100dvh;overflow:hidden;display:grid;grid-template:"side main" minmax(0,1fr)/232px minmax(0,1fr)}
.side{grid-area:side;display:flex;flex-direction:column;gap:24px;border-right:1px solid var(--line);padding:20px 16px 20px var(--safe-l)}
.brand{display:flex;align-items:center;gap:10px}.brand b{font-size:1.25rem;letter-spacing:.06em}
.nav{display:flex;flex-direction:column;gap:4px}
.nav button{display:flex;align-items:center;gap:12px;background:none;border:0;border-radius:99px;padding:10px 16px;text-align:left}
.nav button:hover{background:var(--sunken)}.nav button[aria-current=page]{background:var(--accent-soft);font-weight:700}
.nav svg{width:22px;height:22px;flex:none;stroke:currentColor;fill:none;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
.side .state{margin-top:auto}
.main{grid-area:main;min-width:0;min-height:0;display:flex;flex-direction:column}
.view{flex:1;min-height:0;overflow-y:auto;padding:28px var(--safe-r) 28px var(--safe-l)}
.col{max-width:700px;margin-inline:auto;display:flex;flex-direction:column;gap:22px}
.me{align-self:flex-end;max-width:85%;background:var(--accent-soft);border-radius:18px 18px 4px 18px;padding:10px 16px;white-space:pre-wrap;overflow-wrap:anywhere}
.it{display:grid;grid-template-columns:34px minmax(0,1fr);gap:12px;align-items:start}
.it .body{display:flex;flex-direction:column;gap:8px;padding-top:4px;overflow-wrap:anywhere;white-space:pre-wrap}
.it .big{font-size:1.375rem;font-weight:700;line-height:1.35}
.it pre{margin:0;background:var(--sunken);border-radius:10px;padding:12px;overflow-x:auto;white-space:pre;font:.9rem/1.5 "Ubuntu Mono","DejaVu Sans Mono",monospace}
.from{font-size:.8125rem;color:var(--muted)}
.copy{align-self:flex-start;background:none;border:0;padding:4px 0;font-size:.8125rem;color:var(--accent)}.copy:hover{text-decoration:underline}
.view,pre{scrollbar-width:thin;scrollbar-color:var(--line) transparent}
.ask{background:var(--wait-soft);border:1px solid var(--wait);border-radius:16px;padding:16px;display:flex;flex-direction:column;gap:12px;white-space:pre-wrap}
.ask strong{display:block}#talk .ask:not(:has(.row)){background:none;border-color:var(--line)}
.empty{text-align:center;padding:12vh 0 0;display:flex;flex-direction:column;align-items:center;gap:14px}
#newer{position:absolute;bottom:calc(100% + 10px);left:50%;transform:translateX(-50%);white-space:nowrap}
.compose{position:relative;border-top:1px solid var(--line);background:var(--surface);padding:12px var(--safe-r) 12px var(--safe-l)}.compose .col{gap:10px}
.quick{display:flex;gap:8px;overflow-x:auto;padding:3px;scrollbar-width:none}
.quick button{flex:none;background:none;border:1px solid var(--line);border-radius:99px;padding:6px 14px;font-size:.875rem}.quick button:hover{border-color:var(--accent)}
.write{display:flex;gap:10px;align-items:flex-end;margin:0}.write .btn{min-height:50px}
textarea{flex:1;min-width:0;display:block;resize:none;background:var(--bg);border:1px solid var(--line);border-radius:25px;padding:12px 20px;height:50px;max-height:170px;line-height:24px}
textarea::placeholder,input::placeholder{color:var(--muted);opacity:1}textarea::placeholder{white-space:nowrap;overflow:hidden}
.learn{display:grid;grid-template-columns:auto minmax(0,1fr);gap:24px;align-items:center}.learn .txt{display:flex;flex-direction:column;gap:14px}
.list{list-style:none;padding:0;border-top:1px solid var(--line)}
.list li{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:4px 16px;padding:12px 0;border-bottom:1px solid var(--line)}
.sect{display:flex;flex-direction:column;gap:10px}
#log{margin:0;background:var(--sunken);border-radius:10px;padding:12px;max-height:320px;overflow:auto;white-space:pre-wrap;font:.8125rem/1.5 "Ubuntu Mono","DejaVu Sans Mono",monospace}
.notice{background:var(--fg);color:var(--bg);text-align:center;padding:8px var(--safe-r) 8px var(--safe-l);font-size:.875rem}
.ring{display:block;flex:none}.ring circle{fill:none;stroke:var(--line)}.ring circle.on{stroke:var(--accent)}
.think .ring{animation:turn 6s linear infinite}@keyframes turn{to{transform:rotate(360deg)}}
@media (prefers-reduced-motion:reduce){.think .ring{animation:none}}
@media (max-height:420px){.quick{display:none}}
@media (max-width:760px){
body.app{grid-template:"side" auto "main" minmax(0,1fr)/minmax(0,1fr)}
.side{flex-direction:row;align-items:center;justify-content:space-between;gap:12px;border-right:0;border-bottom:1px solid var(--line);background:var(--surface);
padding:calc(10px + env(safe-area-inset-top,0px)) var(--safe-r) 10px var(--safe-l)}
.side .state{margin:0;text-align:right}
.nav{position:fixed;inset:auto 0 0;z-index:5;flex-direction:row;gap:0;background:var(--surface);border-top:1px solid var(--line);
padding:0 var(--safe-r) env(safe-area-inset-bottom,0px) var(--safe-l)}
.nav button,.nav button:hover,.nav button[aria-current=page]{flex:1;flex-direction:column;gap:2px;border-radius:0;padding:8px 0 10px;font-size:.75rem;background:none;color:var(--muted)}
.nav button[aria-current=page]{color:var(--accent)}
.main{padding-bottom:calc(62px + env(safe-area-inset-bottom,0px))}.view{padding-block:20px}
.learn{grid-template-columns:minmax(0,1fr);justify-items:start}}

main.page{max-width:560px;margin:0 auto;padding:24px var(--safe-r) 24px var(--safe-l);display:flex;flex-direction:column;gap:18px}
main.page a{color:var(--accent)}main.page .card{background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:16px;overflow-x:auto}
main.page .card+.card{margin-top:14px}main.page form{display:flex;flex-direction:column;gap:12px;margin:0}
main.page input{width:100%;background:var(--surface);border:1px solid var(--line);border-radius:25px;padding:12px 20px;min-height:50px}
main.page td{padding:4px 14px 4px 0}
"""

JS = r"""
"use strict";
const $ = id => document.getElementById(id), FACH = ["Mathematik","Physik","Programmierung","Sprache","Logik","Forschung"];
const csrf = document.querySelector("meta[name=csrf]").content;
const fine = matchMedia("(pointer: fine)").matches;  // a mouse, so also a keyboard; on a phone Enter makes a new line and nothing takes the focus
let busy = false, shown = null, ended = false, offline = false;
let latest = "", loaded = false;  // the answer that ends the conversation shown here; false: what is shown is not (yet) all of it
let back = "", before = null;  // a text that stands in the field again, and the last answer when it was sent (null: not known)
let end = true, seen = null;  // is the end of the conversation in view; the last end that was: a typed "ja" is meant for that one
let silent = 0;  // how often UGIN was idle with a question open

function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
function ring(size, on, width) {  // six pieces, one per subject; "" = none, undefined = all
  const ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg");
  for (const [k, v] of [["class", "ring"], ["width", size], ["height", size], ["viewBox", "0 0 64 64"], ["aria-hidden", "true"]]) svg.setAttribute(k, v);
  FACH.forEach((f, i) => { const c = document.createElementNS(ns, "circle");
    for (const [k, v] of [["class", on === undefined || on === f ? "on" : ""], ["cx", 32], ["cy", 32], ["r", 25], ["stroke-width", width || 9],
      ["pathLength", 60], ["stroke-dasharray", "7.6 52.4"], ["transform", `rotate(${i * 60 - 87} 32 32)`]]) c.setAttribute(k, v);
    svg.append(c); });
  return svg;
}
async function call(path, data) {
  const r = await fetch(path, data === undefined ? {credentials: "same-origin"} :
    {method: "POST", credentials: "same-origin", headers: {"Content-Type": "application/json", "X-UGIN": csrf}, body: JSON.stringify(data)})
    .catch(() => { throw Object.assign(new Error("UGIN antwortet gerade nicht. Läuft es noch?"), {brief: true}); });  // brief: may work again in a moment
  if (r.redirected || !(r.headers.get("Content-Type") || "").includes("json")) { location.reload(); throw new Error("Bitte neu anmelden."); }
  const v = await r.json();
  if (!r.ok) throw Object.assign(new Error(v.error || "Das hat nicht geklappt."), {brief: r.status >= 500, moved: r.status === 409});
  return v;
}
function notice(text) { $("notice").textContent = text || ""; $("notice").hidden = !text; }
function keep(text) { try { sessionStorage.setItem("entwurf", text); } catch (e) { /* only a convenience */ } }  // survives a new sign-in

function answer(a, last) {  // the parts come from the server (appui.parts)
  if (last) latest = a.id;
  const body = el("div", "body"), plain = a.shown.map(([kind, text]) => kind === "code" ? el("pre", "", text) :
    el("div", {big: "big", note: "from"}[kind] || "", kind === "big" ? text.replace(/(\d) (?=[€$%])/g, "$1 ") : text));  // never "9,60" and "€" on two lines
  if (last && a.ask) {
    const card = el("div", "ask"), row = el("div", "row"), over = el("div", "over", "Diese Frage gilt nicht mehr. Schick den Auftrag bitte noch einmal.");
    over.hidden = true;  // refresh() shows it instead of the buttons
    if (a.ask.title) card.append(el("strong", "", a.ask.title));
    card.append(...plain);
    if (a.ask.plan) card.append(el("div", "", a.ask.plan));
    for (const [label, word, cls] of [["Ja", "ja", "btn first"], ["Nein", "nein", "btn"]]) {
      const b = el("button", cls, label); b.type = "button"; b.onclick = () => send(word, false, a.id); row.append(b); }
    card.append(row, over); body.append(card);
  } else { body.append(...plain); if (a.ask) body.append(el("div", "muted", a.ask.plan ? "Vorschlag: " + a.ask.plan : "Das war nur ein Vorschlag.")); }
  if (a.notes.length) body.append(el("div", "from", a.notes.join("\n")));
  const copy = el("button", "copy", "Kopieren"); copy.type = "button";
  copy.onclick = async () => { try { await navigator.clipboard.writeText(a.raw); copy.textContent = "Kopiert"; } catch (e) { notice("Kopieren geht hier nicht. Markiere den Text."); } };
  body.append(copy);
  const it = el("div", "it"); it.raw = a.raw; it.append(ring(34, a.domain || undefined), body); return it;
}
function look() {  // seen: the question, or without one the last entry, stands in view down to its lower edge
  const c = $("chat"), last = $("talk").querySelector(".ask") || $("talk").lastElementChild;
  if (c.clientHeight && (end || last && last.getBoundingClientRect().bottom <= c.getBoundingClientRect().bottom + 1)) seen = latest;
  $("newer").hidden = seen === latest;
}
function down() { if (end) $("chat").scrollTop = $("chat").scrollHeight; look(); }  // nobody who reads further up is moved
function draw(messages) {
  const c = $("chat"), talk = $("talk"), top = c.scrollTop; if (!c.clientHeight) end = true;
  const words = e => e.raw ?? e.textContent;  // raw: a question looks different once it is answered
  const first = [...talk.children].find(e => e.offsetTop + e.offsetHeight > top), reading = first && words(first), at = first && first.offsetTop;
  talk.replaceChildren(); latest = "";
  if (!messages.length) { const e = el("div", "empty"); e.append(ring(120, undefined, 7), el("h1", "", "Was möchtest du wissen?"), el("p", "muted", "Schreib einfach auf Deutsch.")); talk.append(e); }
  messages.forEach(([role, text, parts], i) => talk.append(role === "user" ? el("div", "me", text) : answer(parts, i === messages.length - 1)));
  if (messages.length && !latest) { const e = el("div", "muted open", "Darauf kam keine Antwort. Schick es bitte noch einmal."); e.hidden = true; talk.append(e); }  // refresh() shows it
  // The oldest messages drop out above: stay at the one being read.
  const same = [...talk.children].filter(e => words(e) === reading).sort((a, b) => Math.abs(a.offsetTop - at) - Math.abs(b.offsetTop - at))[0];
  c.scrollTop = top + (same ? same.offsetTop - at : 0); down();
}
async function history() {
  const all = await call("/api/history");
  if (busy) return;  // sent something meanwhile: send() loads it again
  draw(all); loaded = true;
  const said = all.filter(m => m[0] === "user").pop(), m = $("msg");
  if (back && before !== null && latest !== before && said && said[1] === back && (m.value + "\n").startsWith(back + "\n")) {  // UGIN has it: only its reply got lost
    m.value = m.value.slice(back.length + 1); back = ""; grow(); keep(m.value); }
}
async function send(text, typed, answers = seen) {
  if (busy || !text.trim()) return;
  busy = true; $("send").disabled = true; if (!offline) notice(""); if (fine) $("msg").focus();
  $("talk").querySelectorAll(".empty, .open, .ask .row, .ask .over").forEach(e => e.remove());  // an older question can no longer be answered
  const mine = el("div", "me", text), wait = el("div", "it think"), note = el("div", "body muted", "UGIN denkt nach");
  wait.append(ring(34), note); $("talk").append(mine, wait); end = true; down();
  let sent = null; if (text !== back) before = loaded ? latest : null;  // the same text again: UGIN may have it from the first try
  back = "";
  try {
    sent = await call("/api/message", {text, answers: answers ?? ""});
    if (sent.moved) loaded = false;  // another device went on meanwhile
    if (typed && !$("msg").value) keep("");
    for (let slow = 400, missed = 0; ; slow = Math.min(slow * 1.2, 2000)) {
      await new Promise(r => setTimeout(r, slow));
      let j;
      try { j = await call("/api/job?id=" + encodeURIComponent(sent.job)); missed = 0; }
      catch (e) { if (e.brief && ++missed < 15) continue; throw e; }  // UGIN is still working on it: keep asking for about 25 seconds
      if (j.status === "done") { wait.replaceWith(answer(j.answer, true)); break; }
      if (j.status === "unknown") { loaded = false; break; }
    }
  } catch (e) {
    loaded = false;
    if (sent) { note.textContent = e.message; note.className = "body error"; wait.classList.remove("think"); }
    else {  // UGIN did not take the message: it goes back into the field, before what was typed meanwhile
      mine.remove(); wait.remove(); notice(e.message);
      if (e.brief) offline = true;  // refresh() clears the notice as soon as UGIN answers again
      const m = $("msg");
      if (typed && !e.moved) { back = text; m.value = m.value ? text + "\n" + m.value : text; grow(); }
      if (typed) keep(m.value);  // moved: a "ja" to a question that is over must not wait there for the next question
    }
  }
  busy = false; $("send").disabled = false; down();
  if (!loaded) await history().catch(() => {});  // else refresh() tries again
}

function rows(target, list) {
  $(target).replaceChildren(...list.map(([name, value, good]) => { const li = el("li"); li.append(el("span", "", name), el("span", good === true ? "good" : good === false ? "bad" : "muted", value)); return li; }));
}
async function refresh() {
  let v; const was = latest;
  try {
    v = await call("/api/view");
    if (!busy && latest === was && v.last !== latest) loaded = false;  // the conversation went on elsewhere
    if (!busy && !loaded) await history();
    if (offline) { offline = false; notice(""); }
  } catch (e) { if (ended) return; offline = true; notice(e.message); if (!v) return; }
  const row = $("talk").querySelector(".ask .row"), over = $("talk").querySelector(".ask .over");
  if (row && !busy && v.last === latest) { row.hidden = v.waits === false; over.hidden = !row.hidden; }
  const open = $("talk").querySelector(".open");  // twice in a row: the answer may arrive between the two looks at UGIN
  silent = open && !busy && !v.last && v.busy === false ? silent + 1 : 0;
  if (open) { open.hidden = silent < 2; down(); }
  const same = JSON.stringify(v); if (same === shown) return; shown = same;
  const l = v.learning, on = l.mode === "running";
  $("state-line").textContent = on ? "Lernt gerade" : l.mode === "paused" ? "Macht Pause" : "Lernt nicht";
  $("state-sub").textContent = v.tech[0][1];
  $("learn-head").textContent = l.title; $("learn-sub").textContent = l.text;
  $("ring-big").replaceChildren(ring(168, on ? l.domain || undefined : "", 7));
  $("toggle").textContent = on ? "Pause" : "Weiterlernen"; $("toggle").dataset.op = on ? "learning.pause" : "learning.start"; $("stop").hidden = l.mode === "stopped";
  const s = v.suggestion;
  $("wish").hidden = !s.open; $("wish").dataset.domain = s.domain || "";
  $("wish-head").textContent = `UGIN möchte mehr ${s.domain} üben.`; $("wish-why").textContent = s.reason;
  rows("fields", v.domains); rows("safety", v.safety.rows); rows("tech", v.tech);
  $("safe-head").textContent = v.safety.title; $("safe-note").textContent = v.safety.note;
  document.querySelectorAll("[data-lab]").forEach(b => {  // one lab at a time: its own button stops it, the others wait
    const on = v.lab.active === b.dataset.lab;
    b.textContent = on ? "Stoppen" : b.dataset.word; b.dataset.op = on ? "worldlab.stop" : b.dataset.start; b.disabled = !!v.lab.active && !on; });
  $("lab-state").textContent = v.lab.text; $("lab-error").textContent = v.lab.error;
  if ($("sticks") && v.sticks) $("sticks").textContent = `${v.sticks.online} von ${v.sticks.total} online`;
}
async function act(button) {
  button.disabled = true;
  try { const r = await call("/api/action", {op: button.dataset.op}); shown = null; await refresh();
    notice(button.dataset.lab && $("lab-error").textContent ? "" : r.message); }  // it failed at once: the reason stands below the buttons
  catch (e) { notice(e.message); }
  button.disabled = false;
}
async function decide(accept) {
  try { const r = await call("/api/suggestion", {accept, domain: $("wish").dataset.domain}); shown = null; await refresh(); notice(r.message); }
  catch (e) { notice(e.message); }
}
function go() {
  const v = ["chat", "lernen", "schutz", "mehr"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "chat";
  document.querySelectorAll(".view").forEach(s => { s.hidden = s.id !== v; }); $("compose").hidden = v !== "chat";
  document.querySelectorAll(".nav button").forEach(b => b.dataset.view === v ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current"));
  if (v === "chat") { grow(); down(); }  // neither works while it is hidden
}
$("logo").append(ring(40));
document.querySelector(".nav").onclick = e => { const b = e.target.closest("button"); if (b) location.hash = b.dataset.view; };
addEventListener("hashchange", () => { if (!offline) notice(""); go(); });
document.querySelectorAll("[data-op]").forEach(b => { b.onclick = () => act(b); });
$("quick").onclick = e => { if (e.target.tagName === "BUTTON") send(e.target.textContent); };
$("form").onsubmit = e => {
  e.preventDefault(); const m = $("msg"), text = m.value, most = +m.dataset.max;
  if (busy || !text.trim()) return;
  if (text.length > most) return notice(`Das ist zu lang: ${text.length} Zeichen, höchstens ${most} gehen auf einmal.`);
  m.value = ""; grow(); send(text, true);
};
function grow() {  // at most 170 px, and on a phone held sideways not more than leaves the button in view
  const m = $("msg"); if ($("compose").hidden) return;
  m.style.height = "50px"; m.style.height = Math.max(50, Math.min(m.scrollHeight + 2, 170, innerHeight * .3)) + "px"; down();
}
addEventListener("resize", grow);
$("chat").onscroll = () => { const c = $("chat"); if (c.clientHeight) { end = c.scrollHeight - c.scrollTop - c.clientHeight < 80; look(); } };
$("newer").onclick = () => { end = true; down(); if (fine) $("msg").focus(); };
$("msg").oninput = () => { grow(); keep($("msg").value); };
$("msg").onkeydown = e => { if (fine && e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!e.repeat) $("form").requestSubmit(); } };
const out = document.querySelector("form[action='/logout']"); if (out) out.onsubmit = () => keep("");  // the draft outlives an expired sign-in, not a sign-out
$("wish-yes").onclick = () => decide(true); $("wish-no").onclick = () => decide(false);
$("diag").onclick = async () => { try { $("log").textContent = (await call("/api/diagnostics")).text; $("log").hidden = false; } catch (e) { notice(e.message); } };
let sure = 0;
function unsure() { if (!ended) { sure = 0; $("quit").textContent = "UGIN beenden"; } }
if ($("quit")) $("quit").onclick = async () => {
  if (!sure) { sure = Date.now(); $("quit").textContent = "Wirklich beenden?"; setTimeout(unsure, 8000); return; }
  if (Date.now() - sure < 700) return;  // a double click is no yes
  ended = true;
  try { await call("/api/quit", {}); }
  catch (e) { if (!e.brief) { ended = false; unsure(); return notice(e.message); } }  // brief: the server is gone already
  clearInterval(timer); $("quit").disabled = true; notice("UGIN ist beendet. Du kannst diese Seite schließen.");
};
const timer = setInterval(() => { if (!document.hidden) refresh(); }, 5000);
try { $("msg").value = sessionStorage.getItem("entwurf") || ""; } catch (e) { /* no draft then */ }
go(); if (fine) $("msg").focus();
refresh();  // loads the conversation too
"""

ICONS = {"chat": "M4 5h16v11H9l-5 4z", "lernen": "M3 6c4-1.500 7-.5 9 1.500 2-2 5-3 9-1.500v12c-4-1.500-7-.5-9 1.500-2-2-5-3-9-1.500zM12 7.500V19.500",
         "schutz": "M12 3l8 3v6c0 5-3.500 7.500-8 9-4.500-1.500-8-4-8-9V6zM8.500 12l2.500 2.500 4.500-5", "mehr": "M4 7h16M4 12h16M4 17h16"}


def head(title, extra=""):
    return ('<!doctype html><html lang="de"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
            f'{extra}<title>{html.escape(title)}</title><link rel="stylesheet" href="/static/app.css">')


def app_page(csrf, api, portal=False):
    """The app with the checked version of ``api``; ``portal``: with sticks and sign-out instead of ending UGIN."""
    nav = "".join(f'<button type="button" data-view="{k}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="{d}"/></svg>{k.capitalize()}</button>'
                  for k, d in ICONS.items())
    # Lists and "Woher weißt du das?" came with the box (0.30); before it only what the old chat can do is offered.
    box = importlib.util.find_spec("ugin.boxbrain") is not None
    quick = "".join(f'<button type="button">{text}</button>' for text in ("Hilfe", "15 × 27 erklären")
                    + (("Zeig die Einkaufsliste", "Woher weißt du das?") if box else ()))
    labs = "".join(f'<li><span>{name}<br><span class="muted small">{text}</span></span><button type="button" class="btn" data-lab="{state}" '
                   f'data-word="{word}" data-start="{op}" data-op="{op}">{word}</button></li>' for name, text, state, word, op in (
                       ("Weltlabor", "UGIN übt Wege in kleinen erfundenen Welten", "running", "Starten", "worldlab.start"),
                       ("Schaltlabor", "UGIN übt Schalter, die voneinander abhängen", "switch_learning", "Starten", "switchlab.start"),
                       ("Laborergebnis übernehmen", "prüft zuerst, ob UGIN dadurch besser wird", "checking_transfer", "Prüfen", "worldlab.transfer")))
    csrf = html.escape(csrf)
    if portal:
        own = ('<div class="sect"><h2>Geräte</h2><ul class="list"><li><span>USB-Sticks<br><span class="muted small">andere PCs rechnen beim Training mit, '
               '<a href="/workers">verwalten</a></span></span><span class="muted" id="sticks"></span></li></ul></div>'
               f'<form method="post" action="/logout"><input type="hidden" name="csrf" value="{csrf}"><button class="btn">Abmelden</button></form>')
    else:
        own = ('<div class="row"><button type="button" class="btn" id="quit">UGIN beenden</button></div>'
               '<p class="muted small">Wenn du nur diese Seite schließt, läuft UGIN weiter. Mit ./start.sh öffnest du sie wieder.</p>')
    return (head("UGIN", f'<meta name="csrf" content="{csrf}">') + '<script src="/static/app.js" defer></script></head><body class="app">'
            f'<header class="side"><div class="brand"><span id="logo"></span><b>UGIN</b><span class="muted">{html.escape(api.version[0])}</span></div><nav class="nav" aria-label="Bereiche">{nav}</nav>'
            '<div class="state small"><b id="state-line">Verbindet</b><br><span class="muted" id="state-sub"></span></div></header>'
            '<main class="main"><div class="notice" id="notice" role="status" hidden></div>'
            '<section class="view" id="chat" aria-label="Chat"><div class="col" id="talk" aria-live="polite"></div></section>'
            f'<div class="compose" id="compose"><button type="button" class="btn" id="newer" hidden>Neues weiter unten</button><div class="col"><div class="quick" id="quick">{quick}</div>'
            f'<form class="write" id="form"><textarea id="msg" rows="1" data-max="{api.max_message}" aria-label="Nachricht an UGIN" placeholder="Schreib etwas"></textarea>'
            '<button class="btn first" id="send">Senden</button></form></div></div>'
            '<section class="view" id="lernen" aria-label="Lernen" hidden><div class="col"><div class="learn"><span id="ring-big"></span><div class="txt">'
            '<div><h1 id="learn-head"></h1><p class="muted" id="learn-sub"></p></div><div class="row"><button type="button" class="btn first" id="toggle" data-op="learning.start">Weiterlernen</button>'
            '<button type="button" class="btn" id="stop" data-op="learning.stop">Stopp</button></div></div></div>'
            '<div class="ask" id="wish" hidden><div><strong id="wish-head"></strong><span id="wish-why"></span></div><div class="row">'
            '<button type="button" class="btn first" id="wish-yes">Annehmen</button><button type="button" class="btn" id="wish-no">Ablehnen</button></div></div>'
            '<div class="sect"><h2>Die sechs Fächer</h2><ul class="list" id="fields"></ul></div></div></section>'
            '<section class="view" id="schutz" aria-label="Schutz" hidden><div class="col"><h1 id="safe-head"></h1><ul class="list" id="safety"></ul>'
            '<p class="muted">Freigaben bestätigst du nur am PC in einem eigenen Fenster, nie hier.</p><p class="muted small" id="safe-note"></p></div></section>'
            '<section class="view" id="mehr" aria-label="Mehr" hidden><div class="col"><h1>Mehr</h1><div class="sect"><h2>Labore</h2><ul class="list">'
            f'{labs}</ul><p class="muted small" id="lab-state"></p><p class="error small" id="lab-error"></p></div><div class="sect"><h2>Technik</h2><ul class="list" id="tech"></ul>'
            '<div class="row"><button type="button" class="btn" id="diag">Technische Diagnose</button></div><pre id="log" hidden></pre></div>'
            f'{own}</div></section></main></body></html>').encode()


def plain_page(title, body, nav=""):
    """Sign-in, sticks and short messages in the same look."""
    return (head(f"{title} · UGIN") + f'</head><body><main class="page"><h1>{html.escape(title)}</h1>{nav}{body}</main></body></html>').encode()


# ------------------------------------------------------------------ on the owner's own PC


class LocalUI:
    """The page for the owner's browser on this PC: loopback only, entered with
    a one-time key from a private file that jailed UGIN processes cannot see."""

    def __init__(self, folder, api):
        self.folder, self.api = Path(folder), api
        self.page_file = self.folder / "oberflaeche.html"
        self.lock = threading.Lock()
        self.key, self.sessions = None, set()
        self.csrf = secrets.token_urlsafe(24)  # one for all sessions: a second tab replaces the cookie, the first one must go on working
        ui = self

        class Server(GuardedServer, http.server.ThreadingHTTPServer):
            daemon_threads = True
            max_per_client = 32  # everything here is loopback

        class Handler(LocalHandler):
            owner = ui

        # An own loopback address: browsers send cookies to every port of a host, so 127.0.0.1 would share ours with other services.
        self.host = ".".join(["127", *(str(secrets.randbelow(253) + 2) for _ in range(3))])
        self.server = Server((self.host, 0), Handler)
        self.port = self.server.server_address[1]
        self.origin = f"http://{self.host}:{self.port}"
        self.new_key()

    def new_key(self):
        key = secrets.token_urlsafe(32)
        atomic_write(self.page_file, (
            '<!doctype html><meta charset="utf-8"><title>UGIN</title>'
            f'<meta http-equiv="refresh" content="0;url={self.origin}/start?key={key}">').encode(), mode=0o600)
        self.key = key  # only now: if writing fails, the key in the file still opens the page

    def enter(self, key):
        """The key opens one session and is replaced at once."""
        with self.lock:
            if not hmac.compare_digest(self.key.encode(), key.encode()):
                return None
            self.new_key()
            session = secrets.token_urlsafe(32)
            self.sessions.add(session)
            return session

    def quit(self):
        self.page_file.unlink(missing_ok=True)  # first: a start right after this one must wait, not open a page that is about to die
        threading.Thread(target=self.server.shutdown, daemon=True).start()

    def run(self):
        try:
            self.server.serve_forever()
        except KeyboardInterrupt:  # Strg+C in the terminal ends UGIN like the button does
            pass
        finally:
            self.server.server_close()
            self.page_file.unlink(missing_ok=True)


class LocalHandler(GuardedHandler, http.server.BaseHTTPRequestHandler):
    owner = None
    server_version, sys_version = "UGIN", ""
    timeout = BODY_SECONDS

    def log_message(self, *args):
        pass  # the start key must not reach a log

    def send(self, status, body, kind="text/html; charset=utf-8", cookie=None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for name, value in SECURITY_HEADERS:
            self.send_header(name, value)
        if cookie:
            self.send_header("Set-Cookie", f"{self.cookie_name}={cookie}; Path=/; HttpOnly; SameSite=Strict")
        self.end_headers()
        self.wfile.write(body)

    def json(self, status, value):
        self.send(status, json.dumps(value, ensure_ascii=False, default=str).encode(), "application/json; charset=utf-8")

    @property
    def cookie_name(self):
        return f"ugin_{self.owner.port}"

    def signed_in(self):
        cookies = (part.strip().partition("=") for part in (self.headers.get("Cookie") or "").split(";"))
        return any(name == self.cookie_name and value in self.owner.sessions for name, _, value in cookies)

    def own_host(self):
        if self.headers.get("Host") == f"{self.owner.host}:{self.owner.port}":  # a rebound DNS name never matches
            return True
        self.send(421, plain_page("Falsche Adresse", "<p>Bitte UGIN über ./start.sh öffnen.</p>"))
        return False

    def do_GET(self):
        if not self.own_host():
            return None
        url = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/static/app.css":
            return self.send(200, CSS.encode(), "text/css; charset=utf-8")
        if url.path == "/start":
            session = self.owner.enter(query.get("key", ""))
            if session:  # a page of our own, so the strict cookie travels with the next request
                return self.send(200, (head("UGIN", '<meta http-equiv="refresh" content="0;url=/">') + "</head><body></body></html>").encode(), cookie=session)
        if not self.signed_in():
            return self.send(403, plain_page("Nicht angemeldet", "<p>Diese Adresse gilt nur einmal. Bitte UGIN mit ./start.sh neu öffnen.</p>"))
        if url.path == "/static/app.js":
            return self.send(200, JS.encode(), "text/javascript; charset=utf-8")
        if url.path in ("/", "/start"):
            return self.send(200, app_page(self.owner.csrf, self.owner.api))
        return self.answer(lambda: self.owner.api.get(url.path, query))

    def do_POST(self):
        if not self.own_host():
            return None
        if (not self.signed_in() or not hmac.compare_digest(self.owner.csrf.encode(), (self.headers.get("X-UGIN") or "").encode())
                or self.headers.get("Origin") not in (None, self.owner.origin)):
            return self.json(403, {"error": "Bitte UGIN mit ./start.sh neu öffnen."})
        path = urlsplit(self.path).path
        if path == "/api/quit":
            self.json(200, {})
            return self.owner.quit()
        return self.answer(lambda: self.owner.api.post(path, read_json_body(self)))

    def answer(self, work):
        answer_json(self, work)


def read_json_body(handler):
    size = int(handler.headers.get("Content-Length") or 0)
    if not 0 <= size <= MAX_BODY:
        raise Denied("Anfrage zu groß.")
    timer = deadline(handler.request, BODY_SECONDS)
    try:
        value = json.loads(handler.rfile.read(size) or b"{}")
    finally:
        timer.cancel()
    if not isinstance(value, dict):
        raise Denied("Ungültige Anfrage.")
    return value


class NotRunning(OSError):
    """UGIN is not started; its text is for the owner."""


def answer_json(handler, work):
    """Run one call; its refusal becomes a sentence for the page."""
    try:
        value = work()
    except (Denied, ValueError) as exc:
        return handler.json(409 if str(exc) == MOVED_ON else 400, {"error": str(exc)[:300]})
    except OSError as exc:
        return handler.json(503, {"error": str(exc) if isinstance(exc, NotRunning) else "UGIN ist nicht erreichbar."})
    return handler.json(404, {"error": "Das gibt es hier nicht."}) if value is None else handler.json(200, value)


def browser_folders():
    """The owner's browser profiles. Browsers keep session cookies there in plain text, so the one process
    that reads the internet gets these folders hidden too (its jail shares the network with this page)."""
    home = Path.home()
    names = (".mozilla", ".config/mozilla", ".librewolf", ".config/google-chrome*", ".config/chromium*", ".config/BraveSoftware",
             ".config/microsoft-edge*", ".config/vivaldi*", ".config/opera*", ".config/falkon", "snap/firefox", "snap/chromium", ".var/app")
    return [folder for name in names for folder in sorted(home.glob(name)) if folder.is_dir()]


def local_api(brain, usd):
    return Api(lambda op, params=None: rpc(brain, op, params), lambda: rpc(usd, "health"),
               lambda text: rpc(usd, "research.intent", {"text": text})["ticket"])


def claim(folder):
    """The open lock of the one UGIN that may start from this folder; None if another one runs or is just starting.
    Taken before the first service starts: two starters at once would end each other's services."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(folder, 0o700)
    stream = (folder / "oberflaeche.lock").open("a")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        return None
    stream.truncate(0)
    (folder / "oberflaeche.html").unlink(missing_ok=True)  # left by a crash; its address is dead
    return stream


WINDOW = "fenster"  # stands in the lock of a UGIN that shows the old window: it has no page to wait for


def join(folder, seconds=40):
    """Another UGIN holds this folder. True: its page is open. Its lock: it has just ended (or failed), this start takes
    over. False: it has no page, or no browser opens."""
    folder, waited, until = Path(folder), False, time.monotonic() + seconds
    while True:
        if (folder / "oberflaeche.html").exists():
            return waited or open_page(folder)  # waited: the other one opens it itself just now, and its key works once
        if lock := claim(folder):
            return lock
        if time.monotonic() > until or (folder / "oberflaeche.lock").read_text() == WINDOW:
            return False
        if not waited:
            print("UGIN startet oder endet gerade, ich warte kurz.", flush=True)
            waited = True
        time.sleep(0.2)


def open_page(folder):
    # Without a display webbrowser would start a text browser inside the terminal.
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) and webbrowser.open(
        (Path(folder) / "oberflaeche.html").resolve().as_uri())


def run_local(folder, brain, usd):
    """Serve the page until the owner ends UGIN; False if no browser opened. The caller holds the folder's ``claim``."""
    ui = LocalUI(folder, local_api(brain, usd))
    if not open_page(folder):
        ui.server.server_close()
        ui.page_file.unlink(missing_ok=True)
        return False
    print("UGIN läuft in deinem Browser. Wieder öffnen: ./start.sh · Beenden: in UGIN unter „Mehr“ oder hier mit Strg+C.", flush=True)

    def hint():  # xdg-open reports success even without any browser
        if not ui.sessions:
            print(f"Kein Browser aufgegangen? Öffne {ui.page_file} in deinem Browser, oder beende UGIN hier mit Strg+C und starte "
                  "./start.sh --window (altes Fenster).", flush=True)

    waiting = threading.Timer(20, hint)
    waiting.daemon = True
    waiting.start()
    try:
        ui.run()
    finally:
        waiting.cancel()
    return True

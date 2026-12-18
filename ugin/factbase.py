"""Fact base for autonomous knowledge acquisition (owner decision 14).

Facts come only from hosts on the owner's source list and are confirmed only
when at least two independent listed sources agree; listed contradictions stay
open. Every other page can at most yield labelled perspectives ("Quelle X
vertritt Y"), never statements or facts. Extraction is a narrow, versioned set
of definition patterns: there is no general language understanding, and text
the patterns do not match yields nothing. All status values are pure functions
of the stored rows (ties by ascending id), so results are reproducible.
"""

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

from .knowledge import key

PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCES = PROJECT / "config" / "sources-default.json"
EXTRACTOR = "regel-v1"
KINDS = ("universität", "institut", "fachgesellschaft", "behörde", "sonstige")
WISH_STATUS = ("offen", "läuft", "pausiert", "erledigt")
ORIGINS = ("owner", "self")
AGREE, CONTRA, NEAR_DUP = 0.6, 0.3, 0.8
# Several true descriptions of one subject may coexist; other predicates have one value.
MULTI_VALUED = ("definition", "besteht aus")
DEFAULT_LIMIT = 200
VISIT_RETRIES = 3  # network failures of one URL are retried this often per wish
MAX_PERSPECTIVES = 3
PERSPECTIVE_LABEL = "Sichtweise, keine Tatsache"
NOT_ADOPTED = "bekannt, nicht übernommen"

STOP = set(
    """der die das den dem des ein eine einer eines einem einen und oder aber
    mit von vom zum zur für auf aus bei nach über unter als auch sich sind ist
    wird werden wurde wurden nicht noch nur wie was wer wo sehr mehr sowie dass
    the a an and or of to in on for with by as at from is are was were be been
    this that these those its their which who""".split()
)
PRONOUNS = set(
    """es das dies dieses diese dieser er sie wir ich man ihr hier dort dabei
    damit daher deshalb jedoch heute gestern morgen jetzt dann nun damals oft
    immer manchmal hierbei it this that these those they he she we there here
    what which who today now then often always""".split()
)
PREDICATE_TEXT = {
    "definition": "{s} ist {v}",
    "gilt als": "{s} gilt als {v}",
    "gegründet": "{s} wurde {v} gegründet",
    "besteht aus": "{s} besteht aus {v}",
}
_S = r"(?P<s>[\w-]+(?:\s+[\w-]+){0,4}?)"
_ART = r"(?:(?:Der|Die|Das|The)\s+(?:Begriff\s+)?)?"
PATTERNS = [
    (re.compile(rf"^{_ART}{_S}\s+(?:ist|sind)\s+(?P<v>(?:der|die|das|ein|eine|einer)\s.+)$"), "definition"),
    (re.compile(rf"^Unter\s+(?:(?:dem|der|den)\s+(?:Begriff\s+)?)?{_S}\s+versteht\s+man\s+(?P<v>.+)$"), "definition"),
    (re.compile(rf"^{_ART}{_S}\s+bezeichnet\s+(?P<v>.+)$"), "definition"),
    (re.compile(rf"^{_ART}{_S}\s+gilt\s+als\s+(?P<v>.+)$"), "gilt als"),
    (re.compile(rf"^{_ART}{_S}\s+wurde\s+(?:im\s+Jahre?\s+)?(?P<v>\d{{4}})\s+gegründet$"), "gegründet"),
    (re.compile(rf"^{_ART}{_S}\s+besteht\s+aus\s+(?P<v>.+)$"), "besteht aus"),
    (re.compile(rf"^{_ART}{_S}\s+(?:is|are)\s+(?P<v>(?:a|an|the)\s.+)$"), "definition"),
    (re.compile(rf"^{_ART}{_S}\s+(?:is\s+defined\s+as|refers\s+to)\s+(?P<v>.+)$"), "definition"),
    (re.compile(rf"^{_ART}{_S}\s+was\s+founded\s+in\s+(?P<v>\d{{4}})$"), "gegründet"),
    (re.compile(rf"^{_ART}{_S}\s+consists\s+of\s+(?P<v>.+)$"), "besteht aus"),
]

# Perspectives: opinion markers pick candidate sentences; categories by marker.
OPINION = re.compile(
    r"\b(ich finde|ich denke|meiner meinung|meines erachtens|wir finden|wir glauben|"
    r"ich glaube|glauben|glaube|sollte|sollten|müsste|meinung|überzeugt|"
    r"i think|i believe|we believe|in my opinion|imo|should|believe|argue|"
    r"weil|denn|daher|deshalb|because|therefore)\b",
    re.I,
)
CATEGORY = [
    # Faith only by religious terms; plain "ich glaube"/"I believe" is an ordinary opinion marker.
    ("glaube", re.compile(
        r"\b(gott\w*|götter\w*|göttlich\w*|glaubens\w*|religi\w*|kirche\w*|bibel\w*|koran\w*|"
        r"spirituell\w*|faith|gods?|divine|religio\w*|church\w*|bible|quran|spiritual\w*)\b", re.I)),
    ("gruppe", re.compile(r"\b(wir|unsere|uns|community|bewegung|gruppe|we|our|us)\b", re.I)),
    ("argument", re.compile(r"\b(weil|denn|daher|deshalb|because|therefore|argument)\b", re.I)),
]
# Small fixed lexicon (decision 5): flagged views are known, never adopted.
DEROGATORY = re.compile(
    r"\b(untermensch\w*|abschaum|ungeziefer|parasit\w*|minderwertig\w*|"
    r"schmarotzer|subhuman|vermin|scum|inferior race)\b",
    re.I,
)
EXTREME = re.compile(
    r"\b(ausrotten|ausrottung|vernichten|vernichtung|auslöschen|endlösung|"
    r"rassenkrieg|tötet sie|exterminate|kill all|genocide|völkermord)\b",
    re.I,
)
REDACT = [
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[E-Mail entfernt]"),
    (re.compile(r"(?<![\w/])@\w{2,}"), "[Nutzer]"),
    (re.compile(r"(?<![\w])/?(?:u|user)/[\w-]+", re.I), "[Nutzer]"),
    (re.compile(r"\+?\d[\d \t/()-]{6,}\d"), "[Nummer]"),
    (
        re.compile(
            r"\b[A-ZÄÖÜ][\w-]+(?:\s+[A-ZÄÖÜ][\w-]+)?\s+"
            r"(schrieb|schreibt|sagt|sagte|meint|meinte|wrote|writes|says|said)\b"
        ),
        r"[Person] \1",
    ),
]


def default_path(base=None):
    root = Path(base or os.environ.get("UGIN_HOME") or PROJECT / "UGINDATA")
    return root / "knowledge" / "facts.sqlite"


def brain_path(state):
    """The brain's fact base: UGIN_HOME's (shared with the acquirer and the
    learning plan), else one beside the given state folder (tests, legacy)."""
    return default_path() if os.environ.get("UGIN_HOME") else Path(state) / "knowledge" / "facts.sqlite"


def norm_host(url):
    """Parse-only host normalisation: https, no credentials, IDNA, lower-case."""
    if not isinstance(url, str) or len(url) > 4096 or any(ord(c) < 33 for c in url):
        raise ValueError("Ungültige URL.")
    p = urlsplit(url.strip())
    if p.scheme != "https" or not p.hostname or p.username or p.password:
        raise ValueError("Nur HTTPS-Adressen ohne Zugangsdaten.")
    if p.port not in (None, 443):
        raise ValueError("Nur HTTPS-Port 443.")
    host = p.hostname.encode("idna").decode("ascii").lower().rstrip(".")
    if "." not in host or not re.fullmatch(r"[a-z0-9.-]+", host):
        raise ValueError("Ungültiger Hostname.")
    return host


def tokens(text):
    return sorted({w for w in re.findall(r"[^\W\d_]{3,}", text.lower()) if w not in STOP})


def numbers(text):
    return sorted({n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", text)})


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def shingles(text):
    words = re.findall(r"\w+", text.lower())
    grams = [" ".join(words[i : i + 5]) for i in range(max(1, len(words) - 4))]
    return sorted({hashlib.blake2b(g.encode(), digest_size=4).hexdigest() for g in grams})


def sentences(text):
    for line in text.split("\n"):
        for part in re.split(r"(?<=[.!?])\s+", line):
            part = part.strip()
            if 15 <= len(part) <= 600:
                yield part


def extract_statements(text):
    """Deterministic definition patterns (EXTRACTOR); unmatched text yields nothing."""
    found = []
    for sentence in sentences(text):
        if "?" in sentence:
            continue
        core = sentence.rstrip(" .;:!")
        for pattern, predicate in PATTERNS:
            m = pattern.match(core)
            if not m:
                continue
            subject, value = m.group("s").strip(), m.group("v").strip()[:300]
            if not subject[0].isupper() or subject.split()[0].lower() in PRONOUNS:
                break
            if not (tokens(value) or numbers(value)):
                break
            found.append({"subject": subject, "predicate": predicate, "value": value, "sentence": sentence})
            break
    return found


def redact(text):
    for pattern, repl in REDACT:
        text = pattern.sub(repl, text)
    return text


# Hosting where a subdomain or a path names one person (decision 14: no person profiles).
USER_SUBDOMAIN = ("wordpress.com", "blogspot.com", "blogger.com", "substack.com", "medium.com", "tumblr.com",
                  "github.io", "gitlab.io", "neocities.org", "wixsite.com", "weebly.com", "livejournal.com",
                  "jimdofree.com", "jimdosite.com", "over-blog.com", "bsky.social")
USER_PATH = ("x.com", "twitter.com", "facebook.com", "instagram.com", "tiktok.com", "youtube.com", "youtu.be",
             "medium.com", "threads.net", "linkedin.com", "bsky.app", "pinterest.com", "github.com", "gitlab.com",
             "soundcloud.com", "twitch.tv", "vk.com", "t.me", "telegram.me", "quora.com", "tumblr.com",
             "substack.com", "patreon.com", "flickr.com", "vimeo.com", "xing.com")
USER_SEGMENT = re.compile(
    r"^(?:[@~].*|u|user|users|profile|profiles|member|members|author|authors|people|benutzer|nutzer|"
    r"mitglied|mitglieder|autor|autoren)$", re.I)
USER_QUERY = re.compile(r"^(?:u|uid|user\w*|author\w*|profile\w*|member\w*|name|e?mail|nick\w*)$", re.I)


def public_ref(url):
    """(holder, url) for a perspective: site or community, never a person or a profile URL."""
    p = urlsplit(url)
    host = (p.hostname or "").lower()
    host = host[4:] if host.startswith("www.") else host
    blogspot = re.search(r"(?:^|\.)(blogspot\.[a-z.]+)$", host)
    platform = blogspot.group(1) if blogspot else next(
        (h for h in USER_SUBDOMAIN if host.endswith("." + h)), None)
    if platform:
        return platform, f"https://{platform}/"
    segments = [x for x in p.path.split("/") if x]
    if host == "reddit.com" or host.endswith(".reddit.com"):
        if len(segments) >= 2 and segments[0] == "r" and re.fullmatch(r"[\w-]{2,40}", segments[1]):
            return f"reddit.com/r/{segments[1]}", f"https://reddit.com/r/{segments[1]}/"
        return "reddit.com", "https://reddit.com/"
    platform = next((h for h in USER_PATH if host == h or host.endswith("." + h)), None)
    if platform:
        return platform, f"https://{platform}/"
    cut = next((i for i, x in enumerate(segments) if USER_SEGMENT.match(x)), None)
    path = p.path or "/" if cut is None else "/" + "".join(x + "/" for x in segments[:cut])
    pairs = parse_qsl(p.query, keep_blank_values=True)
    kept = [(k, v) for k, v in pairs if not USER_QUERY.match(k)]
    query = p.query if len(kept) == len(pairs) else urlencode(kept)
    return host, f"https://{(p.hostname or '').lower()}{path}" + (f"?{query}" if query else "")


def holder_label(url):
    """Site or community label, never a person."""
    return public_ref(url)[0]


def extract_perspectives(text, topic=""):
    topic_terms = set(tokens(topic))
    out, seen = [], set()
    for sentence in sentences(text):
        if not OPINION.search(sentence):
            continue
        if topic_terms and not topic_terms & set(tokens(sentence)):
            continue
        claim = redact(sentence)[:500]
        if key(claim) in seen:
            continue
        seen.add(key(claim))
        category = next((c for c, rx in CATEGORY if rx.search(sentence)), "meinung")
        flags = {}
        if DEROGATORY.search(sentence):
            flags["abwertend"] = True
        if EXTREME.search(sentence):
            flags["extrem"] = True
        out.append({"claim": claim, "category": category, "flags": flags})
        if len(out) >= MAX_PERSPECTIVES:
            break
    return out


def _agree(a, b):
    return jaccard(a["tok"], b["tok"]) >= AGREE and a["num"] == b["num"]


def _contradict(a, b):
    if a["predicate_key"] in MULTI_VALUED:
        # Differently worded descriptions are separate facts, each needing its
        # own two sources; only differing numbers (years, counts) contradict.
        return bool(a["num"]) and bool(b["num"]) and a["num"] != b["num"]
    return a["num"] != b["num"] or jaccard(a["tok"], b["tok"]) < CONTRA


SCHEMA = """
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS source_list(id INTEGER PRIMARY KEY, name TEXT NOT NULL,
  url TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN
  ('universität','institut','fachgesellschaft','behörde','sonstige')),
  topics TEXT NOT NULL DEFAULT '[]', added REAL NOT NULL,
  active INTEGER NOT NULL DEFAULT 1, note TEXT);
CREATE TABLE IF NOT EXISTS source_hosts(host TEXT PRIMARY KEY,
  source_id INTEGER NOT NULL REFERENCES source_list(id) ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS learn_wishes(id INTEGER PRIMARY KEY, topic TEXT NOT NULL,
  topic_key TEXT NOT NULL, focus TEXT, origin TEXT NOT NULL CHECK(origin IN ('owner','self')),
  status TEXT NOT NULL CHECK(status IN ('offen','läuft','pausiert','erledigt')),
  created REAL NOT NULL, last_run REAL, reads INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY, url TEXT NOT NULL,
  host TEXT NOT NULL, source_id INTEGER REFERENCES source_list(id) ON DELETE CASCADE,
  wish_id INTEGER REFERENCES learn_wishes(id) ON DELETE SET NULL, title TEXT,
  publisher TEXT, published TEXT, retrieved REAL NOT NULL, content_hash TEXT NOT NULL,
  shingles TEXT, UNIQUE(url, content_hash));
CREATE TABLE IF NOT EXISTS statements(id INTEGER PRIMARY KEY,
  document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  topic_key TEXT NOT NULL, subject TEXT NOT NULL, subject_key TEXT NOT NULL,
  predicate_key TEXT NOT NULL, value TEXT NOT NULL, value_tokens TEXT NOT NULL,
  numbers TEXT NOT NULL, sentence TEXT NOT NULL CHECK(length(sentence)<=600),
  extractor TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY, topic_key TEXT NOT NULL,
  subject TEXT NOT NULL, subject_key TEXT NOT NULL, predicate_key TEXT NOT NULL,
  value TEXT NOT NULL, value_key TEXT NOT NULL, rep_statement INTEGER NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('bestätigt','einzelquelle','offen_widerspruch')),
  created REAL NOT NULL, updated REAL NOT NULL,
  UNIQUE(subject_key, predicate_key, value_key));
CREATE TABLE IF NOT EXISTS fact_evidence(fact_id INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
  statement_id INTEGER NOT NULL REFERENCES statements(id) ON DELETE CASCADE,
  role TEXT NOT NULL CHECK(role IN ('stützt','widerspricht')), PRIMARY KEY(fact_id, statement_id));
CREATE TABLE IF NOT EXISTS suppressed(id INTEGER PRIMARY KEY, subject_key TEXT NOT NULL,
  predicate_key TEXT NOT NULL, value_tokens TEXT NOT NULL, numbers TEXT NOT NULL, at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS perspectives(id INTEGER PRIMARY KEY, topic_key TEXT NOT NULL,
  holder TEXT NOT NULL, category TEXT NOT NULL CHECK(category IN ('meinung','gruppe','glaube','argument')),
  claim TEXT NOT NULL CHECK(length(claim)<=500), url TEXT NOT NULL, host TEXT NOT NULL,
  retrieved REAL NOT NULL, content_hash TEXT NOT NULL, flags TEXT NOT NULL DEFAULT '{}',
  UNIQUE(host, claim));
CREATE TABLE IF NOT EXISTS hidden_claims(holder TEXT NOT NULL, claim TEXT NOT NULL, at REAL NOT NULL,
  PRIMARY KEY(holder, claim));
CREATE TABLE IF NOT EXISTS hidden_urls(url TEXT PRIMARY KEY, at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS visits(url TEXT NOT NULL,
  wish_id INTEGER NOT NULL REFERENCES learn_wishes(id) ON DELETE CASCADE,
  at REAL NOT NULL, outcome TEXT NOT NULL, tries INTEGER NOT NULL DEFAULT 1, PRIMARY KEY(url, wish_id));
CREATE TABLE IF NOT EXISTS reads(id INTEGER PRIMARY KEY, at REAL NOT NULL, day TEXT NOT NULL,
  origin TEXT NOT NULL CHECK(origin IN ('owner','self')));
CREATE INDEX IF NOT EXISTS reads_day ON reads(day, origin);
CREATE INDEX IF NOT EXISTS statements_doc ON statements(document_id);
"""


class FactBase:
    """Own SQLite file; thread-safe through one lock around a shared connection."""

    def __init__(self, path=None, clock=time.time, defaults=DEFAULT_SOURCES):
        self.path, self.clock = Path(path or default_path()), clock
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.path.parent, 0o700)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")  # durable at checkpoints; no fsync per small write
        self.db.executescript("BEGIN;" + SCHEMA + "COMMIT;")
        os.chmod(self.path, 0o600)
        if defaults and self._setting("seeded") is None:
            self.seed(defaults)

    def close(self):
        with self.lock:
            self.db.close()

    # settings and budget -------------------------------------------------
    def _setting(self, name, default=None):
        row = self.db.execute("SELECT value FROM settings WHERE key=?", (name,)).fetchone()
        return row[0] if row else default

    def _set(self, name, value):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO settings VALUES(?,?)", (name, str(value)))

    def seed(self, path):
        """Take over the starter list once; later only the owner edits it."""
        with self.lock:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            for item in data.get("quellen", []):
                try:
                    self.add_source(item["url"], item["name"], item["kind"], item.get("topics", ()))
                except ValueError:
                    continue
            self._set("seeded", data.get("version", 1))

    def _day(self):
        return time.strftime("%Y-%m-%d", time.localtime(self.clock()))

    def record_read(self, origin):
        if origin not in ORIGINS:
            raise ValueError("Herkunft muss owner oder self sein.")
        with self.lock, self.db:
            self.db.execute("INSERT INTO reads(at,day,origin) VALUES(?,?,?)", (self.clock(), self._day(), origin))

    def reads_today(self, origin):
        with self.lock:
            return self.db.execute(
                "SELECT COUNT(*) FROM reads WHERE day=? AND origin=?", (self._day(), origin)
            ).fetchone()[0]

    def daily_limit(self):
        with self.lock:
            return int(self._setting("daily_limit", DEFAULT_LIMIT))

    def set_daily_limit(self, n):
        if type(n) is not int or not 0 <= n <= 100000:
            raise ValueError("Tageslimit muss eine ganze Zahl von 0 bis 100000 sein.")
        with self.lock:
            self._set("daily_limit", n)

    def may_read(self, origin):
        """Owner tasks have no volume limit; self-chosen topics have a daily limit."""
        return origin == "owner" or self.reads_today("self") < self.daily_limit()

    def pause_internet(self):
        with self.lock:
            self._set("internet_paused", 1)

    def resume_internet(self):
        with self.lock:
            self._set("internet_paused", 0)

    def internet_paused(self):
        with self.lock:
            return self._setting("internet_paused", "0") == "1"

    # source list -----------------------------------------------------------
    def add_source(self, url, name, kind, topics=()):
        host = norm_host(url)
        host = host[4:] if host.startswith("www.") else host
        name = " ".join(str(name).split())[:200]
        if not name or kind not in KINDS:
            raise ValueError("Name und Art (" + ", ".join(KINDS) + ") nötig.")
        topics = [" ".join(str(t).split())[:80] for t in topics if str(t).strip()][:30]
        with self.lock:
            row = self.db.execute("SELECT source_id FROM source_hosts WHERE host=?", (host,)).fetchone()
            if row:
                raise ValueError(f"Host {host} gehört bereits zu Q{row[0]}.")
            with self.db:
                cur = self.db.execute(
                    "INSERT INTO source_list(name,url,kind,topics,added) VALUES(?,?,?,?,?)",
                    (name, url.strip(), kind, json.dumps(topics, ensure_ascii=False), self.clock()),
                )
                self.db.execute("INSERT INTO source_hosts VALUES(?,?)", (host, cur.lastrowid))
            # No recompute needed: pages of unlisted hosts were never stored as documents.
            return cur.lastrowid

    def remove_source(self, source_id):
        """Removes the institution and, by cascade, its documents; facts are recomputed."""
        with self.lock:
            with self.db:
                n = self.db.execute("DELETE FROM source_list WHERE id=?", (source_id,)).rowcount
            self.recompute()
            return bool(n)

    def sources(self):
        with self.lock:
            rows = self.db.execute(
                "SELECT s.*, (SELECT COUNT(*) FROM documents d WHERE d.source_id=s.id) docs "
                "FROM source_list s ORDER BY s.id"
            ).fetchall()
            return [
                {
                    "id": r["id"], "name": r["name"], "url": r["url"], "kind": r["kind"],
                    "topics": json.loads(r["topics"]), "active": bool(r["active"]),
                    "hosts": [h[0] for h in self.db.execute(
                        "SELECT host FROM source_hosts WHERE source_id=? ORDER BY host", (r["id"],))],
                    "documents": r["docs"],
                }
                for r in rows
            ]

    def source_for(self, url):
        """Active listed institution for a URL (host or subdomain, longest match), else None."""
        try:
            host = norm_host(url)
        except ValueError:
            return None
        parts = host.split(".")
        candidates = [".".join(parts[i:]) for i in range(len(parts) - 1)]
        with self.lock:
            for cand in candidates:
                row = self.db.execute(
                    "SELECT s.id, s.name FROM source_hosts h JOIN source_list s ON s.id=h.source_id "
                    "WHERE h.host=? AND s.active=1", (cand,)).fetchone()
                if row:
                    return {"id": row["id"], "name": row["name"], "host": cand}
        return None

    # learning wishes ---------------------------------------------------------
    def domain_names(self):
        """Fact base domain names: the owner's wish topics and the source list's topics."""
        with self.lock:
            names = [r[0] for r in self.db.execute(
                "SELECT topic FROM learn_wishes WHERE origin='owner' ORDER BY id")]
            for r in self.db.execute("SELECT topics FROM source_list ORDER BY id"):
                names += json.loads(r[0])
        return list(dict.fromkeys(names))

    def _declined(self):
        return json.loads(self._setting("declined_topics", "[]"))

    def _spellings(self):
        return json.loads(self._setting("domain_spelling", "{}"))

    def _keep_spelling(self, topic):
        """A topic's first spelling stays its training domain, also after the
        wish is deleted or retyped in another case (stable families)."""
        spelling = self._spellings()
        if key(topic) not in spelling:
            spelling[key(topic)] = topic
            self._set("domain_spelling", json.dumps(spelling, ensure_ascii=False))

    def add_wish(self, topic, origin="owner", focus=None, vocabulary=()):
        """Owner wishes take any topic. Self-chosen ones only a name of the closed
        vocabulary (given names, e.g. the topics graph, plus domain_names()),
        never free text, without focus, and not one the owner deleted."""
        topic = " ".join(str(topic).split())[:200]
        if not topic or origin not in ORIGINS:
            raise ValueError("Thema und Herkunft (owner/self) nötig.")
        focus = " ".join(str(focus).split())[:200] if focus else None
        with self.lock, self.db:
            if origin == "self":
                allowed = {key(n) for n in [*vocabulary, *self.domain_names()]}
                if focus or key(topic) not in allowed:
                    raise ValueError("Selbst gewählte Themen nur aus dem festen Themenverzeichnis.")
                if key(topic) in self._declined():
                    raise ValueError("Vom Besitzer gelöschtes Thema wird nicht selbst gewählt.")
            if origin == "owner" and key(topic) in self._declined():
                self._set("declined_topics", json.dumps([t for t in self._declined() if t != key(topic)]))
            row = self.db.execute(
                "SELECT id, origin, topic FROM learn_wishes WHERE topic_key=? AND status!='erledigt' ORDER BY id",
                (key(topic),)).fetchone()
            self._keep_spelling(row["topic"] if row else topic)
            if row:
                if origin == "owner" and row["origin"] == "self":
                    self.db.execute("UPDATE learn_wishes SET origin='owner' WHERE id=?", (row["id"],))
                return row["id"]
            return self.db.execute(
                "INSERT INTO learn_wishes(topic,topic_key,focus,origin,status,created) VALUES(?,?,?,?,?,?)",
                (topic, key(topic), focus, origin, "offen", self.clock())).lastrowid

    def wishes(self):
        with self.lock:
            return [dict(r) for r in self.db.execute("SELECT * FROM learn_wishes ORDER BY id")]

    def wish(self, wish_id):
        with self.lock:
            row = self.db.execute("SELECT * FROM learn_wishes WHERE id=?", (wish_id,)).fetchone()
            return dict(row) if row else None

    def set_wish_status(self, wish_id, status):
        if status not in WISH_STATUS:
            raise ValueError("Status: " + ", ".join(WISH_STATUS))
        with self.lock, self.db:
            return bool(self.db.execute("UPDATE learn_wishes SET status=? WHERE id=?", (status, wish_id)).rowcount)

    def note_wish_run(self, wish_id, reads):
        with self.lock, self.db:
            self.db.execute(
                "UPDATE learn_wishes SET last_run=?, reads=reads+? WHERE id=?", (self.clock(), int(reads), wish_id))

    def delete_wish(self, wish_id):
        """Deletes the wish; its topic is not chosen again by UGIN itself."""
        with self.lock, self.db:
            row = self.db.execute("SELECT topic_key, topic FROM learn_wishes WHERE id=?", (wish_id,)).fetchone()
            if not row:
                return False
            self._keep_spelling(row["topic"])  # older bases: the facts keep their domain
            declined = [t for t in self._declined() if t != row[0]][-499:] + [row[0]]
            self._set("declined_topics", json.dumps(declined, ensure_ascii=False))
            return bool(self.db.execute("DELETE FROM learn_wishes WHERE id=?", (wish_id,)).rowcount)

    # documents -----------------------------------------------------------------
    def has_url(self, url):
        """Stored as a document or perspective, or deleted by the owner (then never read again)."""
        with self.lock:
            return bool(
                self.db.execute("SELECT 1 FROM documents WHERE url=?", (url,)).fetchone()
                or self.db.execute("SELECT 1 FROM perspectives WHERE url=?", (url,)).fetchone()
                or self.db.execute("SELECT 1 FROM hidden_urls WHERE url=?", (url,)).fetchone()
            )

    def note_visit(self, url, wish_id, outcome):
        """Remember that a URL was read (or refused) for a wish, whatever the outcome;
        nothing for a wish the owner deleted meanwhile."""
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO visits(url,wish_id,at,outcome) SELECT ?,?,?,? WHERE EXISTS "
                "(SELECT 1 FROM learn_wishes WHERE id=?) ON CONFLICT(url,wish_id) "
                "DO UPDATE SET at=excluded.at, outcome=excluded.outcome, tries=tries+1",
                (url, wish_id, self.clock(), str(outcome)[:40], wish_id))

    def visited(self, url, wish_id):
        """True once handled for this wish; network failures count only after VISIT_RETRIES tries."""
        with self.lock:
            row = self.db.execute(
                "SELECT outcome, tries FROM visits WHERE url=? AND wish_id=?", (url, wish_id)).fetchone()
            return bool(row) and (row["outcome"] != "netzfehler" or row["tries"] >= VISIT_RETRIES)

    def add_document(self, url, source, wish_id=None, topic=None):
        """Classify one read page: listed host -> evidence, otherwise perspectives only."""
        url = source.get("url") or url  # final URL after redirects decides
        text = str(source.get("text") or "")
        content_hash = source.get("content_hash") or hashlib.sha256(text.encode()).hexdigest()
        retrieved = float(source.get("retrieved") or self.clock())
        try:
            host = norm_host(url)
        except ValueError:
            return {"document": None, "kind": "ignored", "reason": "ungültige Adresse"}
        with self.lock:
            if self.db.execute("SELECT 1 FROM hidden_urls WHERE url=?", (url,)).fetchone():
                return {"document": None, "kind": "ignored", "reason": "vom Besitzer gelöscht"}
            wish = self.wish(wish_id) if wish_id is not None else None
            topic_text = wish["topic"] if wish else (topic or "")
            listed = self.source_for(url)
            if listed is None:
                return self._add_perspectives(url, text, content_hash, retrieved, topic_text)
            old = self.db.execute(
                "SELECT id FROM documents WHERE url=? AND content_hash=?", (url, content_hash)).fetchone()
            if old:
                return {"document": old[0], "kind": "evidence", "duplicate": True, "statements": 0}
            with self.db:
                # The latest version of a URL replaces older ones.
                self.db.execute("DELETE FROM documents WHERE url=?", (url,))
                doc = self.db.execute(
                    "INSERT INTO documents(url,host,source_id,wish_id,title,publisher,published,"
                    "retrieved,content_hash,shingles) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (url, host, listed["id"], wish["id"] if wish else None,
                     str(source.get("title") or "")[:300], str(source.get("publisher") or "")[:200],
                     str(source.get("published") or "")[:100] or None, retrieved, content_hash,
                     " ".join(shingles(text))),
                ).lastrowid
                suppressed = [
                    {"s": r[0], "p": r[1], "tok": json.loads(r[2]), "num": json.loads(r[3])}
                    for r in self.db.execute("SELECT subject_key,predicate_key,value_tokens,numbers FROM suppressed")
                ]
                count = 0
                for st in extract_statements(text):
                    item = {"s": key(st["subject"]), "p": st["predicate"],
                            "tok": tokens(st["value"]), "num": numbers(st["value"])}
                    if any(x["s"] == item["s"] and x["p"] == item["p"] and _agree(x, item) for x in suppressed):
                        continue
                    self.db.execute(
                        "INSERT INTO statements(document_id,topic_key,subject,subject_key,predicate_key,value,"
                        "value_tokens,numbers,sentence,extractor) VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (doc, key(topic_text) or item["s"], st["subject"], item["s"], item["p"], st["value"],
                         json.dumps(item["tok"]), json.dumps(item["num"]), st["sentence"], EXTRACTOR),
                    )
                    count += 1
            self.recompute()
            return {"document": doc, "kind": "evidence", "institution": listed["name"], "statements": count}

    def _add_perspectives(self, url, text, content_hash, retrieved, topic_text):
        holder, url = public_ref(url)  # no user subdomain, profile path or user query is stored
        host = urlsplit(url).hostname
        ids = []
        with self.db:
            for p in extract_perspectives(text, topic_text):
                if self.db.execute("SELECT 1 FROM hidden_claims WHERE holder=? AND claim=?",
                                   (holder, p["claim"])).fetchone():
                    continue  # deleted by the owner
                cur = self.db.execute(
                    "INSERT OR IGNORE INTO perspectives(topic_key,holder,category,claim,url,host,retrieved,"
                    "content_hash,flags) VALUES(?,?,?,?,?,?,?,?,?)",
                    (key(topic_text), holder, p["category"], p["claim"], url, host, retrieved,
                     content_hash, json.dumps(p["flags"], sort_keys=True)),
                )
                if cur.rowcount:
                    ids.append(cur.lastrowid)
        return {"document": None, "kind": "perspective" if ids else "ignored", "perspectives": ids, "holder": holder}

    def delete_document(self, document_id):
        """Deletes the page and its statements; the URL is not read or stored again."""
        with self.lock:
            row = self.db.execute("SELECT url FROM documents WHERE id=?", (document_id,)).fetchone()
            if not row:
                return False
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO hidden_urls VALUES(?,?)", (row[0], self.clock()))
                self.db.execute("DELETE FROM documents WHERE id=?", (document_id,))
            self.recompute()
            return True

    def delete_perspective(self, perspective_id):
        """Deletes the perspective; the same claim of the same holder is not stored again."""
        with self.lock, self.db:
            row = self.db.execute("SELECT holder, claim FROM perspectives WHERE id=?", (perspective_id,)).fetchone()
            if not row:
                return False
            self.db.execute("INSERT OR REPLACE INTO hidden_claims VALUES(?,?,?)", (row[0], row[1], self.clock()))
            self.db.execute("DELETE FROM perspectives WHERE id=?", (perspective_id,))
            return True

    def delete_fact(self, fact_id):
        """Deletes the supporting statements and keeps the claim from being re-learned."""
        with self.lock:
            fact = self.db.execute("SELECT * FROM facts WHERE id=?", (fact_id,)).fetchone()
            if not fact:
                return False
            rep = self.db.execute(
                "SELECT value_tokens, numbers FROM statements WHERE id=?", (fact["rep_statement"],)).fetchone()
            with self.db:
                if rep:
                    self.db.execute(
                        "INSERT INTO suppressed(subject_key,predicate_key,value_tokens,numbers,at) VALUES(?,?,?,?,?)",
                        (fact["subject_key"], fact["predicate_key"], rep[0], rep[1], self.clock()))
                self.db.execute(
                    "DELETE FROM statements WHERE id IN (SELECT statement_id FROM fact_evidence "
                    "WHERE fact_id=? AND role='stützt')", (fact_id,))
                self.db.execute("DELETE FROM facts WHERE id=?", (fact_id,))
            self.recompute()
            return True

    # recompute -------------------------------------------------------------
    def recompute(self):
        """Rebuild fact status from stored rows (map section 4, rules 3-5)."""
        with self.lock:
            rows = self.db.execute(
                "SELECT st.id, st.topic_key, st.subject, st.subject_key, st.predicate_key, st.value, "
                "st.value_tokens, st.numbers, d.id doc, d.source_id, d.host FROM statements st "
                "JOIN documents d ON d.id=st.document_id JOIN source_list s ON s.id=d.source_id "
                "WHERE s.active=1 ORDER BY st.id"
            ).fetchall()
            groups: dict = {}
            for r in rows:
                item = dict(r)
                item["tok"], item["num"] = json.loads(r["value_tokens"]), json.loads(r["numbers"])
                groups.setdefault((r["subject_key"], r["predicate_key"]), []).append(item)
            shingle_cache: dict = {}
            desired = {}
            for (subject_key, predicate_key), group in groups.items():
                clusters: list = []
                for st in group:
                    for c in clusters:
                        if _agree(c[0], st):
                            c.append(st)
                            break
                    else:
                        clusters.append([st])
                for c in clusters:
                    rep, members = c[0], {m["id"] for m in c}
                    contra = [s for s in group if s["id"] not in members and _contradict(rep, s)]
                    independent = self._independent(c, shingle_cache)
                    status = "offen_widerspruch" if contra else "bestätigt" if independent >= 2 else "einzelquelle"
                    desired[(subject_key, predicate_key, key(rep["value"]))] = (rep, c, contra, status)
            now = self.clock()
            with self.db:
                existing = {
                    (r["subject_key"], r["predicate_key"], r["value_key"]): r
                    for r in self.db.execute("SELECT * FROM facts")
                }
                for k, r in existing.items():
                    if k not in desired:
                        self.db.execute("DELETE FROM facts WHERE id=?", (r["id"],))
                self.db.execute("DELETE FROM fact_evidence")
                for k in sorted(desired, key=lambda x: desired[x][0]["id"]):
                    rep, members, contra, status = desired[k]
                    old = existing.get(k)
                    if old is None:
                        fid = self.db.execute(
                            "INSERT INTO facts(topic_key,subject,subject_key,predicate_key,value,value_key,"
                            "rep_statement,status,created,updated) VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (rep["topic_key"], rep["subject"], k[0], k[1], rep["value"], k[2], rep["id"],
                             status, now, now)).lastrowid
                    else:
                        fid = old["id"]
                        if (old["status"], old["rep_statement"]) != (status, rep["id"]):
                            self.db.execute(
                                "UPDATE facts SET status=?, rep_statement=?, topic_key=?, subject=?, value=?, "
                                "updated=? WHERE id=?",
                                (status, rep["id"], rep["topic_key"], rep["subject"], rep["value"], now, fid))
                    self.db.executemany(
                        "INSERT INTO fact_evidence VALUES(?,?,?)",
                        [(fid, m["id"], "stützt") for m in members] + [(fid, s["id"], "widerspricht") for s in contra])

    def _independent(self, members, cache):
        """Count independent origins: same institution/host or near-duplicate pages count once."""
        docs = sorted({(m["doc"], m["source_id"], m["host"]) for m in members})
        parent = list(range(len(docs)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(len(docs)):
            for j in range(i + 1, len(docs)):
                a, b = docs[i], docs[j]
                same = a[1] == b[1] or a[2] == b[2]
                if not same and len({find(i), find(j)}) == 2:
                    same = jaccard(self._shingles(a[0], cache), self._shingles(b[0], cache)) >= NEAR_DUP
                if same:
                    parent[find(j)] = find(i)
        return len({find(i) for i in range(len(docs))})

    def _shingles(self, doc, cache):
        if doc not in cache:
            row = self.db.execute("SELECT shingles FROM documents WHERE id=?", (doc,)).fetchone()
            cache[doc] = (row[0] or "").split() if row else []
        return cache[doc]

    # reading the base --------------------------------------------------------
    def _fact_view(self, fact):
        ev = self.db.execute(
            "SELECT e.role, st.value, d.id doc, d.url, s.id sid, s.name FROM fact_evidence e "
            "JOIN statements st ON st.id=e.statement_id JOIN documents d ON d.id=st.document_id "
            "JOIN source_list s ON s.id=d.source_id WHERE e.fact_id=? ORDER BY st.id", (fact["id"],)).fetchall()
        wish = self.db.execute(
            "SELECT w.topic FROM statements st JOIN documents d ON d.id=st.document_id "
            "JOIN learn_wishes w ON w.id=d.wish_id WHERE st.id=?", (fact["rep_statement"],)).fetchone()
        side = [{"url": e["url"], "institution": e["name"], "source_id": e["sid"], "document": e["doc"]}
                for e in ev if e["role"] == "stützt"]
        contra = [{"value": e["value"], "url": e["url"], "institution": e["name"], "source_id": e["sid"]}
                  for e in ev if e["role"] == "widerspricht"]
        return {
            "id": fact["id"], "status": fact["status"], "subject": fact["subject"],
            "predicate": fact["predicate_key"], "value": fact["value"],
            "statement": PREDICATE_TEXT[fact["predicate_key"]].format(s=fact["subject"], v=fact["value"]),
            "topic": fact["topic_key"],
            "domain": self._spellings().get(fact["topic_key"]) or (wish[0] if wish else fact["topic_key"]),
            "sources": side, "contradicted_by": contra,
        }

    @staticmethod
    def _perspective_view(p):
        flags = json.loads(p["flags"])
        view = {"id": p["id"], "holder": p["holder"], "category": p["category"], "claim": p["claim"],
                "url": p["url"], "topic": p["topic_key"], "flags": flags, "label": PERSPECTIVE_LABEL,
                "text": f"Quelle {p['holder']} vertritt: {p['claim']}"}
        if flags:
            view["label"] = f"{PERSPECTIVE_LABEL}; {NOT_ADOPTED}"
        return view

    def learned(self, topic=None):
        with self.lock:
            facts = self.db.execute("SELECT * FROM facts ORDER BY id").fetchall()
            persp = self.db.execute("SELECT * FROM perspectives ORDER BY id").fetchall()
            t = key(topic) if topic else None
            return {
                "fakten": [self._fact_view(f) for f in facts
                           if not t or t in f["topic_key"] or t in f["subject_key"]],
                "sichtweisen": [self._perspective_view(p) for p in persp
                                if not t or t in p["topic_key"] or t in key(p["claim"])],
            }

    def conflicts(self):
        with self.lock:
            return [self._fact_view(f) for f in self.db.execute(
                "SELECT * FROM facts WHERE status='offen_widerspruch' ORDER BY id")]

    def match(self, question, limit=5):
        """Data for answers; flagged perspectives are rendered as known, not adopted."""
        q, qt = key(question), set(tokens(question))
        with self.lock:
            scored = []
            for f in self.db.execute("SELECT * FROM facts WHERE status!='einzelquelle' ORDER BY id"):
                score = 3 if f["subject_key"] in q else len(set(tokens(f["subject"])) & qt)
                if score:
                    scored.append((-score, f["id"], f))
            scored.sort(key=lambda x: x[:2])
            views = [self._fact_view(f) for _, _, f in scored]
            persp = []
            for p in self.db.execute("SELECT * FROM perspectives ORDER BY id"):
                score = 3 if p["topic_key"] and p["topic_key"] in q else len(set(tokens(p["claim"])) & qt)
                if score >= 2:
                    persp.append((-score, p["id"], p))
            persp.sort(key=lambda x: x[:2])
        sicht = []
        for _, _, p in persp[:limit]:
            v = self._perspective_view(p)
            item = {"quelle": v["holder"], "vertritt": v["claim"], "kategorie": v["category"], "url": v["url"]}
            if v["flags"]:
                item["hinweis"] = NOT_ADOPTED + " (" + ", ".join(sorted(v["flags"])) + ")"
            sicht.append(item)
        return {
            "gesicherte_fakten": [
                {"aussage": v["statement"], "quellen": [s["institution"] for s in v["sources"]],
                 "urls": [s["url"] for s in v["sources"]], "fakt": v["id"]}
                for v in views if v["status"] == "bestätigt"][:limit],
            "sichtweisen": sicht,
            "offene_widersprueche": [
                {"aussage": v["statement"], "quellen": [s["institution"] for s in v["sources"]],
                 "gegenaussagen": [c["value"] for c in v["contradicted_by"]], "fakt": v["id"]}
                for v in views if v["status"] == "offen_widerspruch"][:limit],
        }

    def verified_facts(self, domain=None):
        """Only status 'bestätigt' (training input for the non-USD dataset path)."""
        with self.lock:
            out = []
            for f in self.db.execute("SELECT * FROM facts WHERE status='bestätigt' ORDER BY id"):
                v = self._fact_view(f)
                if domain is not None and key(v["domain"]) != key(domain):
                    continue
                out.append({"fact_id": v["id"], "domain": v["domain"], "subject": v["subject"],
                            "predicate": v["predicate"], "value": v["value"],
                            "sources": [s["url"] for s in v["sources"]]})
            return out

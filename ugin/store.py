"""SQLite-Gedächtnis: getrennte Rollen, Provenienz, Historie, kein automatischer Trainingsimport."""

import json
import sqlite3
import threading
import time
from pathlib import Path

from .common import canonical


class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=10)
        self.db.execute("PRAGMA journal_mode=WAL")
        # Gedächtnis/Live-Ereignisse blockieren Chat nicht mit einem fsync pro
        # Nachricht. WAL hält die DB konsistent; bei Stromverlust können jüngste
        # Einträge fehlen. Modellzeiger und USD-Freigaben bleiben separat FULL/fsync.
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.lock = threading.RLock()
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT OR IGNORE INTO metadata VALUES('schema','1');
        CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, at REAL, role TEXT, body TEXT);
        CREATE TABLE IF NOT EXISTS knowledge(id INTEGER PRIMARY KEY, at REAL, kind TEXT,
          topic TEXT, content TEXT, provenance TEXT, status TEXT, revision INTEGER DEFAULT 1);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, at REAL, kind TEXT, body TEXT);
        CREATE TABLE IF NOT EXISTS domains(id INTEGER PRIMARY KEY, name TEXT UNIQUE,
          status TEXT, parent TEXT, reason TEXT, revision INTEGER DEFAULT 1);
        CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS tasks(id INTEGER PRIMARY KEY, split TEXT, task_key TEXT UNIQUE,
          body TEXT, status TEXT DEFAULT 'ungelöst', attempts INTEGER DEFAULT 0);
        """)
        if (
            self.db.execute("SELECT value FROM metadata WHERE key='schema'").fetchone()[
                0
            ]
            != "1"
        ):
            raise RuntimeError("Unbekannte Datenbankversion; Migration erforderlich.")
        self.db.commit()

    def execute(self, sql, args=()):
        with self.lock, self.db:
            return self.db.execute(sql, args)

    def event(self, kind, body):
        self.execute(
            "INSERT INTO events(at,kind,body) VALUES(?,?,?)",
            (time.time(), kind, json.dumps(body, ensure_ascii=False)),
        )

    def message(self, role, body):
        if role not in ("user", "assistant"):
            raise ValueError("Unbekannte Chatrolle")
        self.execute(
            "INSERT INTO messages(at,role,body) VALUES(?,?,?)",
            (time.time(), role, body),
        )

    def messages(self, limit=80):
        with self.lock:
            rows = self.db.execute(
                "SELECT role,body FROM messages ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        result, size = [], 0
        for role, body in rows:
            required = len(canonical([role, body]))
            if size + required > (45000 if result else 64000):  # one very long last answer still fits a reply on its own
                break
            result.append((role, body))
            size += required
        return list(reversed(result))

    def remember(self, topic, content, provenance, status="ungeprüft", kind="external"):
        if status not in (
            "ungeprüft",
            "quellenbasiert",
            "mehrfach gestützt",
            "widersprüchlich",
            "veraltet",
            "experimentell bestätigt",
            "verworfen",
        ):
            raise ValueError("Unbekannter Wissensstatus")
        self.execute(
            "INSERT INTO knowledge(at,kind,topic,content,provenance,status) VALUES(?,?,?,?,?,?)",
            (
                time.time(),
                kind,
                topic,
                content,
                json.dumps(provenance, ensure_ascii=False),
                status,
            ),
        )

    def get_state(self, key, default=None):
        with self.lock:
            row = self.db.execute(
                "SELECT value FROM state WHERE key=?", (key,)
            ).fetchone()
        return json.loads(row[0]) if row else default

    def search(self, query, limit=5):
        import re

        if (
            not isinstance(query, str)
            or not 1 <= len(query) <= 500
            or type(limit) is not int
            or not 1 <= limit <= 10
        ):
            raise ValueError("Ungültige Gedächtnissuche")
        terms = set(re.findall(r"\w{3,}", query.casefold()))
        if not terms:
            return []
        with self.lock:
            rows = self.db.execute(
                "SELECT topic,content,provenance,status FROM knowledge WHERE status!='verworfen' ORDER BY id DESC LIMIT 1000"
            ).fetchall()
        scored = []
        for topic, content, provenance, status in rows:
            score = sum(word in (topic + " " + content).casefold() for word in terms)
            if score:
                try:
                    source = json.loads(provenance)
                except ValueError:
                    source = {}
                location = (
                    source.get("url", source.get("kind", "lokaler Eintrag"))
                    if isinstance(source, dict)
                    else "lokaler Eintrag"
                )
                scored.append(
                    (
                        score,
                        {
                            "topic": topic[:200],
                            "content": content[:1200],
                            "source": str(location)[:500],
                            "status": status,
                        },
                    )
                )
        return [
            value
            for _, value in sorted(scored, key=lambda r: r[0], reverse=True)[:limit]
        ]

    def set_state(self, key, value):
        self.execute(
            "INSERT OR REPLACE INTO state VALUES(?,?)", (key, canonical(value).decode())
        )

    def domain(self, name, parent, reason):
        if (
            not name.strip()
            or len(name) > 80
            or not isinstance(reason, str)
            or not 1 <= len(reason) <= 1000
        ):
            raise ValueError("Ungültiger Fachbereich")
        self.execute(
            "INSERT INTO domains(name,status,parent,reason) VALUES(?,'vorgeschlagen',?,?)",
            (name, parent, reason),
        )
        self.event(
            "domain", {"name": name, "status": "vorgeschlagen", "reason": reason}
        )

    def backup(self, target):
        with self.lock:
            dest = sqlite3.connect(target)
            try:
                self.db.backup(dest)
            finally:
                dest.close()

    def close(self):
        with self.lock:
            self.db.close()

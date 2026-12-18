"""Temporal, provenance-bearing claims. Conflict handling never establishes truth.

Subjects and predicates must be supplied explicitly; arbitrary natural-language
contradiction detection is not claimed. All intervals are half-open UTC instants.
"""

import json
import math
import time
import unicodedata


def key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def instant(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Timestamp must be a finite UTC Unix timestamp")
    return float(value)


class Knowledge:
    def __init__(self, store, clock=time.time):
        self.store, self.clock = store, clock
        store.execute("""CREATE TABLE IF NOT EXISTS knowledge_claims(
            id INTEGER PRIMARY KEY AUTOINCREMENT, subject TEXT NOT NULL,
            predicate TEXT NOT NULL, value TEXT NOT NULL, subject_key TEXT NOT NULL,
            predicate_key TEXT NOT NULL, value_key TEXT NOT NULL, source TEXT NOT NULL,
            recorded REAL NOT NULL, valid_from REAL NOT NULL, valid_until REAL,
            retracted INTEGER NOT NULL DEFAULT 0)""")
        store.execute(
            "CREATE INDEX IF NOT EXISTS claim_lookup ON knowledge_claims(subject_key,predicate_key,valid_from,valid_until)"
        )
        store.execute("""CREATE TABLE IF NOT EXISTS knowledge_links(
            origin INTEGER REFERENCES knowledge_claims(id) ON DELETE CASCADE,
            target INTEGER REFERENCES knowledge_claims(id) ON DELETE CASCADE,
            relation TEXT NOT NULL, PRIMARY KEY(origin,target,relation))""")
        store.execute("""CREATE TABLE IF NOT EXISTS knowledge_changes(
            id INTEGER PRIMARY KEY, claim_id INTEGER REFERENCES knowledge_claims(id) ON DELETE CASCADE,
            at REAL NOT NULL, event TEXT NOT NULL, detail TEXT NOT NULL)""")

    def add(
        self,
        subject,
        predicate,
        value,
        source,
        valid_from=None,
        valid_until=None,
        supersedes=None,
    ):
        for text in (subject, predicate, value, source):
            if not isinstance(text, str) or not key(text) or len(text) > 2000:
                raise ValueError(
                    "Claims require nonempty bounded subject, predicate, value and provenance"
                )
        start = instant(self.clock() if valid_from is None else valid_from)
        end = None if valid_until is None else instant(valid_until)
        if end is not None and end <= start:
            raise ValueError("Claim interval must have positive duration")
        with self.store.lock, self.store.db:
            old = None
            if supersedes is not None:
                if type(supersedes) is not int:
                    raise ValueError("Correction requires an existing integer claim ID")
                old = self.store.db.execute(
                    "SELECT subject_key,predicate_key,valid_from,valid_until,retracted FROM knowledge_claims WHERE id=?",
                    (supersedes,),
                ).fetchone()
                if (
                    not old
                    or old[0:2] != (key(subject), key(predicate))
                    or start < old[2]
                    or old[4]
                ):
                    raise ValueError(
                        "Correction must concern the same subject/property and not predate it"
                    )
                if old[3] is not None and start > old[3]:
                    raise ValueError(
                        "Correction must not bridge an unobserved time gap"
                    )
            identifier = self.store.db.execute(
                "INSERT INTO knowledge_claims(subject,predicate,value,subject_key,predicate_key,value_key,source,recorded,valid_from,valid_until) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    subject.strip(),
                    predicate.strip(),
                    value.strip(),
                    key(subject),
                    key(predicate),
                    key(value),
                    source.strip(),
                    self.clock(),
                    start,
                    end,
                ),
            ).lastrowid
            if old:
                self.store.db.execute(
                    "UPDATE knowledge_claims SET valid_until=? WHERE id=?",
                    (start, supersedes),
                )
                self.store.db.execute(
                    "INSERT INTO knowledge_links VALUES(?,?,?)",
                    (identifier, supersedes, "supersedes"),
                )
                self.store.db.execute(
                    "INSERT INTO knowledge_changes(claim_id,at,event,detail) VALUES(?,?,?,?)",
                    (
                        supersedes,
                        self.clock(),
                        "interval_closed_by_correction",
                        json.dumps(
                            {
                                "previous_valid_until": old[3],
                                "replacement": identifier,
                                "effective": start,
                            }
                        ),
                    ),
                )
            self.store.db.execute(
                "INSERT INTO knowledge_changes(claim_id,at,event,detail) VALUES(?,?,?,?)",
                (identifier, self.clock(), "recorded", "{}"),
            )
        return identifier

    def lookup(self, subject, predicate=None, at=None):
        now = instant(self.clock() if at is None else at)
        params = [key(subject)]
        sql = "SELECT id,subject,predicate,value,source,recorded,valid_from,valid_until,retracted,predicate_key,value_key FROM knowledge_claims WHERE subject_key=?"
        if predicate is not None:
            sql += " AND predicate_key=?"
            params.append(key(predicate))
        rows = self.store.execute(sql + " ORDER BY id", params).fetchall()
        active = [
            r for r in rows if not r[8] and r[6] <= now and (r[7] is None or now < r[7])
        ]
        groups: dict[str, set[str]] = {}
        for row in active:
            groups.setdefault(row[9], set()).add(row[10])
        names = (
            "id",
            "subject",
            "predicate",
            "value",
            "source",
            "recorded",
            "valid_from",
            "valid_until",
        )
        return {
            "subject": subject,
            "at": now,
            "status": "conflict"
            if any(len(v) > 1 for v in groups.values())
            else ("unverified" if active else "no_current_claim"),
            "claims": [
                dict(zip(names, row[:8])) | {"conflict": len(groups[row[9]]) > 1}
                for row in active
            ],
            "historical_claim_count": len(rows),
        }

    def related(self, identifier, depth=2):
        if type(identifier) is not int or type(depth) is not int or not 0 <= depth <= 3:
            raise ValueError("Invalid relationship query")
        visited, frontier, edges = {identifier}, {identifier}, []
        for _ in range(depth):
            following = set()
            for current in sorted(frontier):
                for edge in self.store.execute(
                    "SELECT origin,target,relation FROM knowledge_links WHERE origin=? OR target=? ORDER BY origin,target LIMIT 100",
                    (current, current),
                ).fetchall():
                    if edge not in edges:
                        edges.append(edge)
                    following.update(set(edge[:2]) - visited)
            if len(visited | following) > 100:
                raise ValueError("Relationship budget exceeded")
            visited.update(following)
            frontier = following
        return {"nodes": sorted(visited), "edges": edges, "inferred_truth": False}

    def link(self, origin, target, relation):
        if (
            relation not in ("supports", "disputes", "related")
            or type(origin) is not int
            or type(target) is not int
            or origin == target
        ):
            raise ValueError("Invalid explicit evidence relationship")
        self.store.execute(
            "INSERT INTO knowledge_links VALUES(?,?,?)", (origin, target, relation)
        )

    def retract(self, identifier, reason):
        if (
            type(identifier) is not int
            or not isinstance(reason, str)
            or not 1 <= len(reason) <= 2000
        ):
            raise ValueError("Retraction needs claim ID and reason")
        with self.store.lock, self.store.db:
            result = self.store.db.execute(
                "UPDATE knowledge_claims SET retracted=1 WHERE id=?", (identifier,)
            )
            if result.rowcount != 1:
                raise ValueError("Unknown claim")
            self.store.db.execute(
                "INSERT INTO knowledge_changes(claim_id,at,event,detail) VALUES(?,?,?,?)",
                (identifier, self.clock(), "retracted", json.dumps({"reason": reason})),
            )

    def forget(self, identifier):
        self.store.execute(
            "DELETE FROM knowledge_claims WHERE id=?", (int(identifier),)
        )

    def match(self, question):
        rows = self.store.execute(
            "SELECT DISTINCT subject_key FROM knowledge_claims WHERE instr(?,subject_key)>0 ORDER BY length(subject_key) DESC LIMIT 3",
            (key(question),),
        ).fetchall()
        return [self.lookup(row[0]) for row in rows]

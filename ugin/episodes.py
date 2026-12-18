"""Begrenztes episodisches Gedächtnis für tatsächlich ausgeführte Weltaktionen.

Nur neu nachgerechnete Übergänge aus Trainingswelten werden als Replay benutzt.
Kein Abruf früherer Prüfungslösungen bei der Aktionswahl.
"""

import json
import secrets
import time
from dataclasses import asdict

from .common import Denied, canonical
from .corpus import Example
from .worlds import World, describe, step, success


class EpisodeMemory:
    def __init__(self, store):
        self.store = store
        store.execute("""CREATE TABLE IF NOT EXISTS world_episodes(
            id TEXT PRIMARY KEY, at REAL NOT NULL, split TEXT NOT NULL,
            family TEXT NOT NULL, model TEXT NOT NULL, payload TEXT NOT NULL)""")

    def record(self, world, transitions, model, status):
        world.validate()
        if (
            status not in ("success", "step_limit")
            or not transitions
            or len(transitions) > 512
        ):
            return None
        state = (0, 0, 0)
        clean = []
        for row in transitions:
            before, after = tuple(row["before"]), tuple(row["after"])
            if before != state or step(world, before, row["action"]) != after:
                raise Denied("Erfahrung enthält keinen gültigen Referenzübergang.")
            if success(world, state):
                raise Denied(
                    "Erfahrung führt nach abgeschlossenem Ziel weitere Schritte aus."
                )
            clean.append({"before": before, "action": row["action"], "after": after})
            state = after
        if (status == "success") != success(world, state):
            raise Denied("Erfahrungsstatus widerspricht Referenzphysik.")
        payload = {"world": asdict(world), "transitions": clean, "status": status}
        eid = secrets.token_hex(12)
        self.store.execute(
            "INSERT INTO world_episodes VALUES(?,?,?,?,?,?)",
            (
                eid,
                time.time(),
                world.split,
                world.family,
                model,
                canonical(payload).decode(),
            ),
        )
        # Höchstens 128 Episoden, pro Episode höchstens 512 Übergänge.
        self.store.execute(
            "DELETE FROM world_episodes WHERE id NOT IN (SELECT id FROM world_episodes ORDER BY at DESC,id DESC LIMIT 128)"
        )
        return eid

    def summary(self):
        rows = self.store.execute(
            "SELECT split,count(*) FROM world_episodes GROUP BY split"
        ).fetchall()
        return {"episodes": dict(rows), "limit": 128, "inference_retrieval": False}

    def replay_examples(self, limit=512):
        if type(limit) is not int or not 1 <= limit <= 2048:
            raise Denied("Replaybudget: 1–2048 Beispiele.")
        result = {}
        rows = self.store.execute(
            "SELECT split,family,payload FROM world_episodes WHERE split='train' ORDER BY at DESC,id DESC LIMIT 64"
        ).fetchall()
        for split, family, payload in rows:
            record = json.loads(payload)
            data = dict(record["world"])
            data["door"] = tuple(data["door"])
            world = World(**data).validate()
            if split != world.split or world.split != "train" or family != world.family:
                raise Denied(
                    "Beschädigte Replayzuordnung; keine Prüfwelten als Lehrdaten."
                )
            if world.task not in (1, 2, 4):
                continue
            for row in record["transitions"]:
                before, after = tuple(row["before"]), tuple(row["after"])
                if step(world, before, row["action"]) != after:
                    raise Denied("Beschädigter Replayübergang.")
                example = Example(
                    "Forschung",
                    describe(world, before) + " nach " + row["action"] + "?",
                    ",".join(map(str, after)),
                    world.family,
                    "Eigene Welt-Erfahrung; erneut durch Referenzphysik geprüft",
                )
                result[example.id] = example
                if len(result) >= limit:
                    return list(result.values())
        return list(result.values())

    def checked_training_episodes(self, limit=4):
        if type(limit) is not int or not 1 <= limit <= 8:
            raise Denied("Erfahrungsbudget: höchstens acht Episoden je Runde.")
        result = []
        records = self.store.execute(
            "SELECT family,payload FROM world_episodes WHERE split='train' ORDER BY at DESC,id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        for family, payload in records:
            saved = json.loads(payload)
            data = dict(saved["world"])
            data["door"] = tuple(data["door"])
            world = World(**data).validate()
            if world.family != family or world.split != "train":
                raise Denied("Prüferfahrung darf keine Trainingsregel werden.")
            if world.task not in (1, 2, 4):
                continue
            rows = saved["transitions"]
            if not isinstance(rows, list) or not 1 <= len(rows) <= 512:
                raise Denied("Beschädigte Erfahrungsfolge.")
            state = (0, 0, 0)
            for row in rows:
                if tuple(row["before"]) != state or success(world, state):
                    raise Denied("Unterbrochene Erfahrungsfolge.")
                state = step(world, state, row["action"])
                if tuple(row["after"]) != state:
                    raise Denied("Falscher Erfahrungsübergang.")
            if saved["status"] not in ("success", "step_limit") or (
                saved["status"] == "success"
            ) != success(world, state):
                raise Denied("Falscher Erfahrungsabschluss.")
            result.append((world, rows, saved["status"]))
        return result

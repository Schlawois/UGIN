"""R10: while self-improvement has nothing to try, the continuous runner keeps
one learning child (no hourly restart) and hands the turn over, fairly, once
self-improvement has work again. R5/R14: the faster test fixtures
(test_learning_dispatch020's curriculum subset, tests/roundmemo.py) give the
same data as the real functions.

The slots run fake children here, as in test_continuous.
"""

import hashlib
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import roundmemo
from test_continuous import FAKE, REAL_SLEEP, Cool

from ugin import continuous, learningplan, modeldata, selfimprove, studydata

PROJECT = Path(__file__).resolve().parents[1]
# Like FAKE's "wait", but after seeing "stop" it lingers until "release" exists.
LINGER = r"""
import json, pathlib, sys, time
home = pathlib.Path(sys.argv[1])
(home / "started").write_text("1")
while json.loads((home / "request.json").read_text())["desired"] != "stop":
    time.sleep(0.02)
(home / "saw_stop").write_text("1")
while not (home / "release").exists():
    time.sleep(0.02)
print(json.dumps({"phase": "stopped"}))
"""
SLOT_SECONDS = 3600  # continuous.SLOT_SECONDS before R10


def old_slot_command(slot, home):
    """continuous.slot_command before R10, the reference."""
    child = continuous.homes(home)[slot]
    if slot == "learning":
        return [sys.executable, "-m", "ugin.learningplan", "run", "--home", str(child),
                "--max-seconds", str(SLOT_SECONDS)]
    return [sys.executable, "-m", "ugin.selfimprove", "--home", str(child), "cycle",
            "--max-seconds", str(SLOT_SECONDS), "--no-sticks"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class SlotCommandTests(unittest.TestCase):
    def test_default_commands_are_the_old_ones_and_the_long_budget_is_the_cap(self):
        home = Path(tempfile.gettempdir()) / "continuous"
        self.assertEqual(continuous.SLOT_SECONDS, SLOT_SECONDS)
        for slot in continuous.SLOTS:
            self.assertEqual(continuous.slot_command(slot, home), old_slot_command(slot, home))
            self.assertEqual(continuous.slot_command(slot, home, SLOT_SECONDS),
                             old_slot_command(slot, home))
        long = continuous.slot_command("learning", home, continuous.LONG_SLOT_SECONDS)
        old = old_slot_command("learning", home)
        index = old.index("--max-seconds") + 1
        self.assertEqual(long[:index] + long[index + 1:], old[:index] + old[index + 1:])
        self.assertEqual(long[index], "86400")
        with self.assertRaises(ValueError):  # learningplan.run's cap
            learningplan.run(home / "learning", max_seconds=continuous.LONG_SLOT_SECONDS + 1)


class HandoverTests(unittest.TestCase):
    def setUp(self):
        roundmemo.enable(self)  # selfimprove.initialize: rows and prepare
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.home = root / "continuous"
        self.learning, self.si = root / "learning", root / "selfimprove"
        learningplan.initialize(self.learning, rounds=1, steps=4, max_level=1)
        selfimprove.initialize(self.si, level=1, steps=10, seeds=(1, 2), confirm_seeds=(3, 4))
        continuous.initialize(self.home)
        continuous.command(self.home, "run")
        self.modes = {"learning": "wait", "selfimprove": "done"}
        self.commands, self.exhausted, self.checks = [], True, 0

        def command(slot, home, seconds=continuous.SLOT_SECONDS):
            self.commands.append((slot, seconds))
            script = LINGER if self.modes[slot] == "linger" else FAKE
            return [sys.executable, "-c", script, str(continuous.homes(home)[slot]),
                    self.modes[slot]]

        def exhausted(home):
            self.checks += 1
            return {"version": 0} if self.exhausted else None

        for patcher in (
            patch.object(continuous, "slot_command", command),
            patch.object(continuous, "POLL_SECONDS", 0.01),
            patch.object(continuous, "REST_SECONDS", 0.05),
            patch.object(continuous, "RECHECK_SECONDS", 0.05),
            patch.object(continuous, "ThermalGuard", Cool),
            patch.object(continuous, "available_ram", lambda: 10**15),
            patch.object(selfimprove, "exhausted", exhausted),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def state(self):
        return continuous.read(self.home / "state.json")

    def wish(self, home):
        return json.loads((home / "request.json").read_text())["desired"]

    def run_script(self, steps, limit=60):
        """Run the runner; each poll checks the next (condition, action)."""
        deadline = time.monotonic() + limit

        def sleep(seconds):
            REAL_SLEEP(0.01)
            if steps and steps[0][0]():
                steps.pop(0)[1]()
            if time.monotonic() > deadline:
                raise AssertionError(f"scenario stuck, {len(steps)} steps left")

        with patch.object(continuous.time, "sleep", sleep):
            result = continuous.run(self.home)
        self.assertEqual(steps, [])
        return result

    def events(self, kind=None):
        found = continuous.events(self.home, 1000)
        return [e for e in found if kind is None or e["event"] == kind]

    def slots_run(self):
        return [e["slot"] for e in self.events("slot_start")]

    def idle(self):
        return self.state()["slot"] is None

    def test_one_long_learning_child_then_a_fair_handover(self):
        def work_again():
            self.exhausted = False
            self.modes["learning"] = "done"  # later learning slots end at once

        result = self.run_script([
            # Several rechecks while self-improvement stays exhausted: the
            # same child goes on.
            (lambda: (self.learning / "started").exists() and self.checks >= 5, work_again),
            (lambda: len(self.slots_run()) >= 5 and self.idle(),
             lambda: continuous.command(self.home, "stop")),
        ])
        # It started at rotation position 0; without the handover the second
        # learning turn would come first. After it the rotation is as before.
        self.assertEqual(self.slots_run(),
                         ["learning", "selfimprove", "learning", "learning", "selfimprove"])
        self.assertEqual(self.commands, [
            ("learning", continuous.LONG_SLOT_SECONDS), ("selfimprove", SLOT_SECONDS),
            ("learning", SLOT_SECONDS), ("learning", SLOT_SECONDS),
            ("selfimprove", SLOT_SECONDS)])
        self.assertEqual(len(self.events("handover")), 1)
        first = self.events("slot_end")[0]
        # It stopped by itself (exit 0, no SIGTERM/SIGKILL).
        self.assertEqual((first["slot"], first["outcome"], first["code"]),
                         ("learning", "stopped", 0))
        self.assertFalse([e for e in self.events() if e["event"].startswith("owner_")])
        self.assertEqual((result["phase"], result["stop_reason"]), ("stopped", "owner"))
        self.assertEqual(self.state()["totals"], {
            "learning": {"stopped": 1, "completed": 2}, "selfimprove": {"completed": 2}})

    def test_no_handover_while_selfimprove_is_exhausted_or_busy(self):
        busy = []

        def running(home):
            busy.append(1)
            return True

        def start_cycle_by_hand():
            self.exhausted = False  # it has work, but a cycle runs by hand
            patcher = patch.object(selfimprove, "cycle_running", running)
            patcher.start()
            self.addCleanup(patcher.stop)

        self.run_script([
            (lambda: (self.learning / "started").exists() and self.checks >= 5,
             start_cycle_by_hand),
            (lambda: len(busy) >= 5, lambda: continuous.command(self.home, "stop")),
        ])
        self.assertEqual(self.slots_run(), ["learning"])
        self.assertEqual(self.commands, [("learning", continuous.LONG_SLOT_SECONDS)])
        self.assertFalse(self.events("handover"))
        self.assertEqual(self.state()["slots"]["learning"]["last"], "stopped")

    def test_handover_survives_an_owner_pause_and_is_not_an_owner_stop(self):
        self.modes["learning"] = "linger"
        self.run_script([
            (lambda: (self.learning / "started").exists() and self.checks >= 3,
             lambda: setattr(self, "exhausted", False)),
            (lambda: (self.learning / "saw_stop").exists(),
             lambda: continuous.command(self.home, "pause")),
            (lambda: self.wish(self.learning) == "pause",
             lambda: continuous.command(self.home, "run")),
            # Resumed: the handover's stop is written again.
            (lambda: self.wish(self.learning) == "stop",
             lambda: (self.learning / "release").write_text("1")),
            (lambda: "selfimprove" in self.slots_run() and self.idle(),
             lambda: continuous.command(self.home, "stop")),
        ])
        self.assertEqual(self.slots_run(), ["learning", "selfimprove"])
        self.assertEqual(len(self.events("handover")), 1)
        self.assertFalse([e for e in self.events() if e["event"].startswith("owner_")])
        self.assertEqual(self.state()["totals"], {
            "learning": {"stopped": 1}, "selfimprove": {"completed": 1}})

    def test_an_owner_pause_in_the_learning_home_blocks_the_handover(self):
        since = []

        def owner_pause():
            learningplan.command(self.learning, "pause")  # portal or ./train.sh
            self.exhausted = False
            since.append(time.monotonic())

        result = self.run_script([
            (lambda: (self.learning / "started").exists() and self.checks >= 3, owner_pause),
            (lambda: time.monotonic() - since[0] > 0.5,  # ten recheck periods
             lambda: learningplan.command(self.learning, "stop")),
        ])
        self.assertFalse(self.events("handover"))
        self.assertTrue(self.events("owner_stop"))
        self.assertEqual((result["stop_reason"], self.wish(self.home)), ("owner", "stop"))
        self.assertEqual(self.slots_run(), ["learning"])

    def test_an_owner_pause_during_the_handover_wins(self):
        self.modes["learning"] = "linger"
        self.run_script([
            (lambda: (self.learning / "started").exists() and self.checks >= 3,
             lambda: setattr(self, "exhausted", False)),
            (lambda: (self.learning / "saw_stop").exists(),
             lambda: learningplan.command(self.learning, "pause")),  # portal or ./train.sh
            (lambda: self.wish(self.home) == "pause",
             lambda: (self.learning / "release").write_text("1")),
            (lambda: self.idle(), lambda: continuous.command(self.home, "stop")),
        ])
        self.assertEqual(len(self.events("owner_pause")), 1)
        self.assertEqual(self.wish(self.learning), "pause")  # never overwritten
        self.assertEqual(self.slots_run(), ["learning"])  # no self-improvement started

    def test_an_owner_stop_during_the_handover_wins(self):
        self.modes["learning"] = "linger"
        result = self.run_script([
            (lambda: (self.learning / "started").exists() and self.checks >= 3,
             lambda: setattr(self, "exhausted", False)),
            (lambda: (self.learning / "saw_stop").exists(),
             lambda: learningplan.command(self.learning, "stop")),  # same content, new write
            (lambda: self.wish(self.home) == "stop",
             lambda: (self.learning / "release").write_text("1")),
        ])
        self.assertEqual(len(self.events("owner_stop")), 1)
        self.assertEqual((result["stop_reason"], self.wish(self.home)), ("owner", "stop"))
        self.assertEqual(self.slots_run(), ["learning"])

    def test_hourly_slots_when_selfimprove_has_work_or_is_not_in_the_rotation(self):
        self.exhausted = False
        start = []
        self.run_script([
            (lambda: (self.learning / "started").exists(),
             lambda: start.append((time.monotonic(), self.checks))),
            (lambda: time.monotonic() - start[0][0] > 0.3,
             lambda: continuous.command(self.home, "stop")),
        ])
        self.assertEqual(self.commands, [("learning", SLOT_SECONDS)])
        self.assertEqual(self.checks, start[0][1])  # no rechecks during the slot
        self.assertFalse(self.events("handover"))

        self.exhausted, self.commands = True, []
        (self.learning / "started").unlink()
        continuous.write(self.home / "state.json", self.state() | {"rotation": ["learning"]})
        continuous.command(self.home, "run")
        self.run_script([
            (lambda: (self.learning / "started").exists(),
             lambda: continuous.command(self.home, "stop")),
        ])
        self.assertEqual(self.commands, [("learning", SLOT_SECONDS)])


class FixtureDataTests(unittest.TestCase):
    """The faster fixtures give the data of the real functions."""

    def test_roundmemo_rows_are_identical_deep_copies(self):
        reference = roundmemo.ORIGINAL_ROWS(1)
        roundmemo.enable(self)
        first = studydata.rows(1)
        self.assertEqual(first, reference)
        first[0]["answer"] = "changed"
        first.append({})
        self.assertEqual(studydata.rows(1), reference)
        self.assertEqual(studydata.rows(1, context=192, planning=(0, 0)), reference)
        self.assertEqual(studydata.rows(level=1, extras=True), reference)

    def test_roundmemo_prepare_is_byte_identical_and_refuses_like_prepare(self):
        source = PROJECT / "config/model/demo.jsonl"
        calls = []
        real = roundmemo.ORIGINAL_PREPARE
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(roundmemo._PREPARED, clear=True), \
                patch.object(roundmemo, "ORIGINAL_PREPARE",
                             lambda *args: calls.append(args) or real(*args)):
            root = Path(tmp)
            counts = real(source, root / "reference.sqlite", 128)
            roundmemo.enable(self)
            self.assertEqual(modeldata.prepare(source, root / "a" / "data.sqlite", 128), counts)
            self.assertEqual(modeldata.prepare(source, root / "b" / "data.sqlite", 128), counts)
            self.assertEqual(len(calls), 1)  # the second one is the kept copy
            for name in ("a", "b"):
                path = root / name / "data.sqlite"
                self.assertEqual(sha(path), sha(root / "reference.sqlite"))
                self.assertEqual(path.stat().st_mode, (root / "reference.sqlite").stat().st_mode)
                self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["data.sqlite"])
            with self.assertRaisesRegex(ValueError, "new destination"):
                modeldata.prepare(source, root / "b" / "data.sqlite", 128)
            with self.assertRaisesRegex(ValueError, "valid context"):
                modeldata.prepare(source, root / "c.sqlite", 1)
            self.assertEqual(modeldata.prepare(source, root / "d.sqlite", 192),
                             real(source, root / "e.sqlite", 192))
            self.assertEqual(sha(root / "d.sqlite"), sha(root / "e.sqlite"))
            self.assertEqual(modeldata.prepare(source, root / "f.sqlite", 192),
                             real(source, root / "g.sqlite", 192))
            self.assertEqual(sha(root / "f.sqlite"), sha(root / "g.sqlite"))

    def test_dispatch_subset_is_balanced_and_still_staged_in_several_chunks(self):
        from test_learning_dispatch020 import SUBSET_PER_SPLIT, curriculum_subset

        from ugin.dispatch_client import CHUNK

        rows = roundmemo.ORIGINAL_ROWS(0, context=192, planning=(0, 0))
        subset = curriculum_subset(rows)
        self.assertEqual(subset, curriculum_subset(roundmemo.ORIGINAL_ROWS(
            0, context=192, planning=(0, 0))))
        keys = [json.dumps(row, sort_keys=True) for row in rows]
        positions = [keys.index(json.dumps(row, sort_keys=True)) for row in subset]
        self.assertEqual(positions, sorted(positions))  # real rows, original order

        def cells(found):
            return {(row["domain"], modeldata.split_for(row["family"])) for row in found}

        self.assertEqual(cells(subset), cells(rows))  # every domain in every split
        self.assertIn("Planung", {row["domain"] for row in subset})
        self.assertEqual(len(subset), SUBSET_PER_SPLIT * len(cells(rows)))
        self.assertTrue(250 <= len(subset) <= 400, len(subset))
        with tempfile.TemporaryDirectory() as tmp:
            source, data = Path(tmp) / "source.jsonl", Path(tmp) / "data.sqlite"
            source.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                      for row in subset))
            real = roundmemo.ORIGINAL_PREPARE(source, data, 192)
            self.assertTrue(all(real.values()))
            # At least two chunks, so staging still resumes from exact offsets.
            self.assertGreater(data.stat().st_size, CHUNK)

    def test_dispatch_subset_leaves_studydata_caches_whole(self):
        """Only round_data's rows are cut: studydata's own cached known
        questions, routing and chains come from every row (from a subset,
        _chains() would search without end and stay cached for the process)."""
        from test_learning_dispatch020 import curriculum_subset, subset_of

        cached = (studydata._known, studydata._all_questions, studydata._chains)
        whole = [function() for function in cached]
        reference = curriculum_subset(roundmemo.ORIGINAL_ROWS(0, context=192, planning=(0, 0)))
        for function in cached:
            function.cache_clear()
        with patch.object(studydata, "rows", subset_of(studydata.rows)):
            self.assertEqual(studydata.rows(0, context=192, planning=(0, 0)), reference)
            self.assertEqual(studydata.rows(8, extras=False),
                             curriculum_subset(roundmemo.ORIGINAL_ROWS(8, extras=False)))
        self.assertEqual([function() for function in cached], whole)


if __name__ == "__main__":
    unittest.main()

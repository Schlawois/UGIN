"""Pass 2 (P2-B1): the process-tree monitor reads /proc more cheaply with
exactly the old result; a non-UTF-8 process name no longer breaks it."""

import codecs
import contextlib
import locale
import os
import random
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ugin import resourceguard
from ugin.resourceguard import process_tree_usage


# Verbatim copy of the sampler before pass 2 (HEAD 181d1c9); only the fixed
# "/proc" became the ``proc`` argument so it runs on generated trees.
def _old_tree_stat(path):
    raw = path.read_text()
    fields = raw[raw.rfind(")") + 2 :].split()
    return {
        "parent": int(fields[1]),
        "started": int(fields[19]),
        "ticks": sum(int(fields[index]) for index in (11, 12, 13, 14)),
        "rss_pages": max(0, int(fields[21])),
    }


def old_process_tree_usage(pid, proc="/proc"):
    if type(pid) is not int or pid <= 0:
        raise ValueError("A positive process ID is required")
    root = Path(proc) / str(pid) / "stat"
    initial = _old_tree_stat(root)
    snapshot = {pid: initial}
    children: dict[int, list[int]] = {}
    for folder in Path(proc).iterdir():
        if not folder.name.isdecimal() or int(folder.name) == pid:
            continue
        try:
            status = _old_tree_stat(folder / "stat")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        identifier = int(folder.name)
        snapshot[identifier] = status
        children.setdefault(status["parent"], []).append(identifier)
    final = _old_tree_stat(root)
    if final["started"] != initial["started"]:
        raise ProcessLookupError("Supervised process was replaced during sampling")
    selected = set()
    pending = [pid]
    while pending:
        identifier = pending.pop()
        if identifier in selected:
            continue
        selected.add(identifier)
        pending.extend(children.get(identifier, ()))
    return {
        "cpu_seconds": sum(snapshot[p]["ticks"] for p in selected)
        / os.sysconf("SC_CLK_TCK"),
        "rss_bytes": sum(snapshot[p]["rss_pages"] for p in selected)
        * os.sysconf("SC_PAGE_SIZE"),
        "process_count": len(selected),
        "pids": sorted(selected),
    }


COMMS = [b"python3", b"a b", b"(x) y)", b") (", b"tmux: server", b"))", b"(",
         b"", b"kworker/0:1-events", "fünf ☃".encode()]


def stat_line(pid, comm, parent, started=1000, ticks=(1, 2, 3, 4), rss=10, pad=0):
    fields = ["S", str(parent)] + ["0"] * 48  # 52 fields like Linux 6.x
    fields[11:15] = map(str, ticks)
    fields[19], fields[21] = str(started), str(rss)
    return b"%d (%s) " % (pid, comm + b"x" * pad) + " ".join(fields).encode() + b"\n"


class FakeProc:
    def __init__(self, root):
        self.root = Path(root)
        (self.root / "sys").mkdir()
        (self.root / "uptime").write_text("1.0 2.0\n")
        (self.root / "self").symlink_to("sys")

    def add(self, pid, parent, comm=b"worker", **fields):
        folder = self.root / str(pid)
        folder.mkdir(exist_ok=True)
        (folder / "stat").write_bytes(stat_line(pid, comm, parent, **fields))
        return folder / "stat"


@unittest.skipUnless(sys.platform == "linux", "Linux /proc accounting")
class SameResultTests(unittest.TestCase):
    def both(self, pid, proc):
        return process_tree_usage(pid, proc=proc), old_process_tree_usage(pid, proc)

    def test_random_trees_give_exactly_equal_dicts(self):
        rng = random.Random(25)
        hide = os.geteuid() != 0  # root ignores file modes
        for case in range(150):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                proc = FakeProc(tmp)
                pids = rng.sample(range(1, 4_000_000), rng.randint(1, 60))
                for index, pid in enumerate(pids):
                    earlier = pids[:index] or [0]
                    parent = rng.choice(
                        [rng.choice(earlier)] * 6 + [rng.choice(pids), 0, 4_000_001]
                    )
                    proc.add(pid, parent, rng.choice(COMMS),
                             started=rng.randint(0, 10**12),
                             ticks=tuple(rng.randint(0, 10**9) for _ in range(4)),
                             rss=rng.randint(-3, 10**7))
                root = rng.choice(pids[: len(pids) // 4 + 1])  # near the top: big trees
                for pid in rng.sample(pids, len(pids) // 6):
                    if pid == root:
                        continue
                    stat = proc.root / str(pid) / "stat"
                    if rng.random() < 0.5:
                        stat.unlink()  # exited between listing and reading
                    elif hide:
                        stat.chmod(0)  # PermissionError
                new, old = self.both(root, tmp)
                self.assertEqual(new, old)
                self.assertEqual(type(new["cpu_seconds"]), float)

    def test_long_stat_files_are_read_whole(self):
        child = {"started": 99, "ticks": (1, 1, 1, 1), "rss": 3}
        base = len(stat_line(8, b"worker", 7, **child))
        for size in (4095, 4096, 4097, 8191, 8192, 8193, 12_500):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as tmp:
                proc = FakeProc(tmp)
                proc.add(7, 1, ticks=(5, 6, 7, 8), rss=11)
                stat = proc.add(8, 7, pad=size - base, **child)
                self.assertEqual(stat.stat().st_size, size)
                new, old = self.both(7, tmp)
                self.assertEqual(new, old)
                self.assertEqual(new["process_count"], 2)

    def test_process_gone_during_read_is_skipped_in_both(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = FakeProc(tmp)
            proc.add(10, 1)
            proc.add(11, 10)
            proc.add(12, 11)
            proc.add(13, 10)

            def gone(owner, name):
                real = getattr(owner, name)

                def read(path):
                    if str(path).endswith("/11/stat"):
                        raise ProcessLookupError(3, "No such process")
                    return real(path)

                return mock.patch.object(owner, name, read)

            with gone(resourceguard, "_tree_stat"):
                new = process_tree_usage(10, proc=tmp)
            with gone(sys.modules[__name__], "_old_tree_stat"):
                old = old_process_tree_usage(10, tmp)
        self.assertEqual(new, old)
        self.assertEqual(new["pids"], [10, 13])

    def changed_after_first_read(self, owner, name, stat, data):
        real, calls = getattr(owner, name), []

        def read(path):
            result = real(path)
            if not calls:
                if data is None:
                    stat.unlink()
                else:
                    stat.write_bytes(data)
            calls.append(path)
            return result

        return mock.patch.object(owner, name, read)

    def test_root_replaced_or_gone_during_sampling_raises_in_both(self):
        for data, error in (
            (stat_line(20, b"reused", 1, started=1001), ProcessLookupError),
            (None, FileNotFoundError),
        ):
            for owner, name, sample in (
                (resourceguard, "_tree_stat", lambda tmp: process_tree_usage(20, proc=tmp)),
                (sys.modules[__name__], "_old_tree_stat",
                 lambda tmp: old_process_tree_usage(20, tmp)),
            ):
                with (self.subTest(error=error.__name__, sampler=name),
                      tempfile.TemporaryDirectory() as tmp):
                    proc = FakeProc(tmp)
                    stat = proc.add(20, 1, started=1000)
                    proc.add(21, 20)
                    with (self.changed_after_first_read(owner, name, stat, data),
                          self.assertRaises(error)):
                        sample(tmp)

    def test_root_changed_without_reuse_keeps_the_first_reading_in_both(self):
        results = []
        for owner, name, sample in (
            (resourceguard, "_tree_stat", lambda tmp: process_tree_usage(30, proc=tmp)),
            (sys.modules[__name__], "_old_tree_stat",
             lambda tmp: old_process_tree_usage(30, tmp)),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                proc = FakeProc(tmp)
                stat = proc.add(30, 1, started=5, ticks=(1, 1, 1, 1))
                proc.add(31, 30)
                later = stat_line(30, b"busy", 2, started=5, ticks=(9, 9, 9, 9), rss=99)
                with self.changed_after_first_read(owner, name, stat, later):
                    results.append(sample(tmp))
        self.assertEqual(results[0], results[1])

    def test_missing_root_and_invalid_pid_fail_alike(self):
        with tempfile.TemporaryDirectory() as tmp:
            FakeProc(tmp).add(40, 1)
            for sample in (lambda: process_tree_usage(41, proc=tmp),
                           lambda: old_process_tree_usage(41, tmp)):
                with self.assertRaises(FileNotFoundError):
                    sample()
        for value in (0, -1, True, "123", 1.0):
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                process_tree_usage(value)

    def test_malformed_stat_raises_the_same_error_in_both(self):
        cases = (
            (b"50 (short) S 1 0 0\n", IndexError),
            (stat_line(50, b"x", 1).replace(b" S 1 ", b" S one "), ValueError),
            (None, IsADirectoryError),
        )
        for data, error in cases:
            for sample in (lambda tmp: process_tree_usage(49, proc=tmp),
                           lambda tmp: old_process_tree_usage(49, tmp)):
                with (self.subTest(error=error.__name__),
                      tempfile.TemporaryDirectory() as tmp):
                    proc = FakeProc(tmp)
                    proc.add(49, 1)
                    stat = proc.add(50, 49)
                    stat.unlink()
                    if data is None:
                        stat.mkdir()
                    else:
                        stat.write_bytes(data)
                    with self.assertRaises(error):
                        sample(tmp)

    def test_non_utf8_process_name_no_longer_breaks_the_monitor(self):
        for broken in (61, 60):  # a child, then the supervised root itself
            with self.subTest(broken=broken), tempfile.TemporaryDirectory() as tmp:
                proc = FakeProc(tmp)
                proc.add(60, 1, ticks=(3, 3, 3, 3), rss=7)
                proc.add(61, 60, ticks=(1, 2, 0, 0), rss=5)
                proc.add(62, 1)
                expected = old_process_tree_usage(60, tmp)
                proc.add(broken, 60 if broken == 61 else 1, b"\xff\xfe(\x80) z",
                         ticks=(1, 2, 0, 0) if broken == 61 else (3, 3, 3, 3),
                         rss=5 if broken == 61 else 7)
                if codecs.lookup(locale.getpreferredencoding(False)).name == "utf-8":
                    with self.assertRaises(UnicodeDecodeError):
                        old_process_tree_usage(60, tmp)  # the fixed crash
                self.assertEqual(process_tree_usage(60, proc=tmp), expected)

    def test_live_tree_matches_the_old_sampler(self):
        script = (
            "import subprocess, sys, time\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "print(child.pid, flush=True)\n"
            "time.sleep(60)\n"
        )
        process = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE,
                                   text=True)
        child = None
        try:
            child = int(process.stdout.readline())
            try:
                old = old_process_tree_usage(process.pid)
            except UnicodeDecodeError:
                self.skipTest("a host process name is not UTF-8 (old sampler crashes)")
            new = process_tree_usage(process.pid)
            self.assertEqual(new["pids"], old["pids"])
            self.assertEqual(new["pids"], sorted([process.pid, child]))
            self.assertEqual(new["process_count"], old["process_count"])
            self.assertGreater(new["rss_bytes"], 0)
            self.assertEqual(resourceguard._proc_units(),
                             (os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE")))
        finally:
            if child is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(child, signal.SIGKILL)
            process.kill()
            process.wait(timeout=10)
            process.stdout.close()


if __name__ == "__main__":
    unittest.main()

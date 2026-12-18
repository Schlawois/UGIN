"""P0.3: an interrupted training.stage.begin must not block later uploads.

Injected BaseException at every creation step of begin models process death.
Leftovers are quarantined (kept for inspection), never deleted, and quota,
identity, symlink and hardlink checks stay in force.
"""

import json
import os
import unittest
import uuid
from unittest.mock import patch

import test_dispatch_staging020 as staging

from ugin import dispatch_staging
from ugin.common import Denied, canonical


class SimulatedCrash(BaseException):
    pass


class StagingRecoveryTests(unittest.TestCase):
    setUp = staging.PrivateDispatchStagingTests.setUp
    tearDown = staging.PrivateDispatchStagingTests.tearDown
    call = staging.PrivateDispatchStagingTests.call
    begin = staging.PrivateDispatchStagingTests.begin
    chunk = staging.PrivateDispatchStagingTests.chunk
    upload = staging.PrivateDispatchStagingTests.upload

    @property
    def base(self):
        return self.usd.private_staging.base

    @property
    def quarantine(self):
        return self.usd.private_staging.quarantine

    def crash_begin(self, step):
        job = uuid.uuid4().hex
        original_write, original_open = dispatch_staging.atomic_write, os.open

        def write(path, *args, **kwargs):
            if path.name == step:
                raise SimulatedCrash(step)
            return original_write(path, *args, **kwargs)

        def opener(path, flags, *args, **kwargs):
            if step == "payload" and str(path).endswith("data.sqlite"):
                raise SimulatedCrash(step)
            return original_open(path, flags, *args, **kwargs)

        with (
            patch.object(dispatch_staging, "atomic_write", write),
            patch.object(dispatch_staging.os, "open", opener),
            self.assertRaises(SimulatedCrash),
        ):
            self.call("training.stage.begin", {"job": job, "manifest": self.value})
        return job

    def test_crash_at_each_begin_step_quarantines_and_unblocks(self):
        for step in ("manifest.json", "payload", "state.json"):
            with self.subTest(step=step):
                job = self.crash_begin(step)
                self.assertFalse((self.base / job).exists())
                status = self.call("training.stage.status", {"job": job})
                self.assertEqual(status["status"], "quarantined_incomplete")
                self.assertEqual(
                    self.call("training.stage.abort", {"job": job})["status"],
                    "quarantined_incomplete",
                )
                kept = list(self.quarantine.glob(job + "-*"))
                self.assertEqual(len(kept), 1, "leftover is preserved, not deleted")
                # A different upload works within the unchanged quotas.
                other, response = self.upload()
                self.assertEqual(response["status"], "staged")

    def test_legacy_directory_without_state_is_quarantined(self):
        job = uuid.uuid4().hex
        self.call("training.stage.status", {"job": uuid.uuid4().hex})  # creates base
        legacy = self.base / job
        legacy.mkdir(mode=0o700)
        dispatch_staging.atomic_write(
            legacy / "manifest.json", canonical(self.value), mode=0o400
        )
        os.close(os.open(legacy / "data.sqlite", os.O_CREAT | os.O_WRONLY, 0o600))
        self.assertEqual(
            self.call("training.stage.status", {"job": job})["status"],
            "quarantined_incomplete",
        )
        _, response = self.upload()
        self.assertEqual(response["status"], "staged")

    def test_hard_kill_temporary_file_is_quarantined_too(self):
        self.call("training.stage.status", {"job": uuid.uuid4().hex})
        job = uuid.uuid4().hex
        folder = self.base / (".preparing-" + job)
        folder.mkdir(mode=0o700)
        temporary = folder / ".ugin-ab12CD_9"
        temporary.write_bytes(canonical(self.value)[:10])
        temporary.chmod(0o600)
        _, response = self.upload()
        self.assertEqual(response["status"], "staged")
        (kept,) = self.quarantine.glob(job + "-*")
        self.assertTrue((kept / ".ugin-ab12CD_9").exists())

    def test_incomplete_entry_with_payload_bytes_is_refused_not_deleted(self):
        self.call("training.stage.status", {"job": uuid.uuid4().hex})
        job = uuid.uuid4().hex
        legacy = self.base / job
        legacy.mkdir(mode=0o700)
        (legacy / "manifest.json").write_text(json.dumps(self.value))
        (legacy / "manifest.json").chmod(0o600)
        (legacy / "data.sqlite").write_bytes(b"unexpected")
        (legacy / "data.sqlite").chmod(0o600)
        with self.assertRaises(Denied):
            self.call("training.stage.status", {"job": job})
        self.assertTrue((legacy / "data.sqlite").exists())

    def test_symlinked_incomplete_entry_is_refused(self):
        self.call("training.stage.status", {"job": uuid.uuid4().hex})
        target = self.root / "elsewhere"
        target.mkdir(mode=0o700)
        (self.base / (".preparing-" + uuid.uuid4().hex)).symlink_to(target)
        with self.assertRaises(Denied):
            self.begin()
        self.assertTrue(target.exists())

    def test_hardlinked_incomplete_payload_is_refused(self):
        self.call("training.stage.status", {"job": uuid.uuid4().hex})
        folder = self.base / (".preparing-" + uuid.uuid4().hex)
        folder.mkdir(mode=0o700)
        outside = self.root / "outside-manifest.json"
        outside.write_text(json.dumps(self.value))
        outside.chmod(0o600)
        os.link(outside, folder / "manifest.json")
        with self.assertRaises(Denied):
            self.begin()
        self.assertTrue((folder / "manifest.json").exists())

    def test_quarantine_is_bounded(self):
        with patch.object(dispatch_staging, "MAX_QUARANTINED", 3):
            for _ in range(3):
                self.crash_begin("state.json")
                self.call("training.stage.status", {"job": uuid.uuid4().hex})
            self.crash_begin("state.json")
            with self.assertRaises(Denied):
                self.begin()
        self.assertEqual(len(list(self.quarantine.iterdir())), 3)

"""Real socket approval/worker/review; synthetic continuation is labelled explicitly."""

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from ugin import studydata
from ugin.common import Denied, rpc, serve
from ugin.dispatch_service import DispatchUSD
from ugin.learningplan import command, initialize, run
from ugin.modeldata import file_digest, prepare, split_for
from ugin.modelnet import Client, Queue, make_server, work_once
from ugin.security import build_manifest
from ugin.trainservice import read
from ugin.trainsettings import checkpoint_settings

PROJECT = Path(__file__).resolve().parent.parent
# The full level-0 curriculum is several MB and private USD staging moves
# 32 KiB per 2.1 s step (minutes per round). The rounds here learn from a
# balanced subset of the real rows instead: still several chunks per job, so
# staging resumes from exact offsets, but seconds before dispatch.
STAGE_SECONDS = 60
SUBSET_PER_SPLIT = 12


def curriculum_subset(rows):
    """Deterministic: the first rows of every domain (Planung and the focus
    candidates included) in each split."""
    taken: dict[tuple, int] = {}
    subset = []
    for row in rows:
        key = row["domain"], split_for(row["family"])
        if taken.get(key, 0) < SUBSET_PER_SPLIT:
            taken[key] = taken.get(key, 0) + 1
            subset.append(row)
    return subset


def subset_of(rows):
    """``rows`` cut to the subset for its callers; studydata's own (cached)
    chains and routing still see every row."""
    inner = []

    def subset_rows(*args, **kwargs):
        if inner:
            return rows(*args, **kwargs)
        inner.append(True)
        try:
            return curriculum_subset(rows(*args, **kwargs))
        finally:
            inner.pop()

    return subset_rows


@unittest.skipUnless(
    sys.platform == "linux" and importlib.util.find_spec("torch"),
    "Actual Linux supervisor and worker require optional Torch",
)
class LearningDispatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.socket = self.root / "usd.sock"
        config = self.root / "security-config"
        shutil.copytree(PROJECT / "config", config)
        build_manifest(config, [config / "core.json", config / "policy.json"])
        self.admin_uid = 0 if os.getuid() else 10001
        previous_umask = os.umask(0o077)
        try:
            self.service = DispatchUSD(
                self.root / "service",
                config,
                brain_uid=os.getuid(),
                admin_uid=self.admin_uid,
                owner_uid=os.getuid(),
                suu_socket="unused",
                production=False,
            )
            self.queue = Queue(self.service.root / "usd/distributed")
            self.queue.add_worker("local", self.root / "worker.json")
        finally:
            os.umask(previous_umask)
        self.stop = threading.Event()
        self.errors, self.requests, self.workers = [], [], []
        self.rpc_calls = []

        def handler(uid, message):
            self.rpc_calls.append((uid, message["op"]))
            return self.service.handle(uid, message)

        def serve_usd():
            try:
                serve(self.socket, handler, self.stop, mode=0o600)
            except Exception as exc:
                self.errors.append(exc)

        # Fixture limitation: genuine SO_PEERCRED and approvals, but no installed
        # production SÜU or root-separated service. Never claim deployment proof.
        self.health = patch.object(
            self.service, "healthy", return_value={"integrity": True}
        )
        self.health.start()
        self.usd = threading.Thread(target=serve_usd, daemon=True)
        self.usd.start()
        deadline = time.monotonic() + 5
        while not self.socket.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(self.socket.exists(), self.errors)
        with self.assertRaises(Denied):
            rpc(self.socket, "admin.open")
        self.http = make_server(self.queue, "127.0.0.1", 0)
        self.http_thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.http_thread.start()
        self.client = Client(
            f"http://127.0.0.1:{self.http.server_port}",
            read(self.root / "worker.json"),
        )
        self.coordinator = None
        self.home = self.root / "learning"

    def tearDown(self):
        self.stop.set()
        if (self.home / "request.json").is_file():
            command(self.home, "stop")
        if self.coordinator:
            self.coordinator.join(timeout=45)
        self.http.shutdown()
        self.http.server_close()
        self.http_thread.join(timeout=5)
        self.usd.join(timeout=5)
        self.health.stop()
        self.temp.cleanup()

    def admin(self, operation, params=None):
        return self.service.handle(
            self.admin_uid,
            {
                "v": 1,
                "id": uuid.uuid4().hex,
                "op": operation,
                "params": params or {},
            },
        )

    def setup_learning(self, rounds):
        model = self.root / "config.json"
        model.write_text(
            json.dumps(
                {
                    "width": 8,
                    "layers": 1,
                    "heads": 2,
                    "context": 192,
                    "expansion": 2,
                    "checkpoint_blocks": False,
                }
            )
        )
        source = self.root / "audit.jsonl"
        source.write_text(
            "".join(
                json.dumps(
                    {
                        "domain": domain,
                        "question": f"fresh audit {domain} {index}?",
                        "answer": "ja",
                        "family": f"worker-audit-{index}",
                        "provenance": "independent test-only reference",
                        "license": "project-owned",
                    }
                )
                + "\n"
                for domain in (
                    "Sprache",
                    "Mathematik",
                    "Physik",
                    "Logik",
                    "Forschung",
                    "Programmierung",
                )
                for index in range(40)
            )
        )
        audit = self.root / "audit.sqlite"
        prepare(source, audit, 192)
        workflow = self.root / "workflow.json"
        workflow.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "usd_socket": str(self.socket),
                    "research_learning": False,
                    "code": None,
                    "architecture": None,
                    "distributed": {
                        "config_root": str(self.service.config),
                        "queue_home": str(self.service.root / "usd/distributed"),
                        "worker": "local",
                        "audit": str(audit),
                    },
                }
            )
        )
        initialize(
            self.home,
            rounds=rounds,
            steps=1,
            max_level=0,
            config=model,
            strategy_mode="adaptive",
            meta_steps=1,
            workflow=workflow,
        )
        # round_data (in this process) is the only caller of the rows here.
        subset = patch.object(studydata, "rows", subset_of(studydata.rows))
        subset.start()
        self.addCleanup(subset.stop)

    def start_independent_approver_and_worker(self, expected_jobs):
        def coordinate():
            try:
                deadline = time.monotonic() + 480 + 2 * STAGE_SECONDS
                seen, opened = set(), 0.0
                while not self.stop.is_set() and time.monotonic() < deadline:
                    # Admin sessions last 600 s; staging makes the wait longer.
                    if time.monotonic() - opened > 500:
                        session = self.admin("admin.open")["session"]
                        opened = time.monotonic()
                    pending = self.admin("admin.pending", {"session": session})
                    for row in pending:
                        if row["id"] in seen:
                            continue
                        self.assertEqual(row["action"], "training.dispatch")
                        self.assertEqual(row["effects"]["recipient_worker"], "local")
                        self.assertIsNone(self.queue.claim("local"))
                        code = self.admin(
                            "admin.challenge",
                            {
                                "session": session,
                                "request": row["id"],
                            },
                        )["code"]
                        result = self.admin(
                            "admin.confirm",
                            {
                                "session": session,
                                "request": row["id"],
                                "code": code,
                                "digest": row["digest"],
                            },
                        )
                        self.requests.append({"request": row, "result": result})
                        seen.add(row["id"])
                        self.workers.append(
                            work_once(
                                self.root / ("worker-" + str(len(seen))),
                                self.client,
                                max_steps=1,
                                max_seconds=120,  # loading the several-MB level data
                            )
                        )
                    if len(seen) == expected_jobs:
                        return
                    self.stop.wait(2.1)
                if not self.stop.is_set():
                    raise AssertionError(
                        "Expected new concrete dispatch request did not arrive"
                    )
            except Exception as exc:
                self.errors.append(exc)
                command(self.home, "stop")

        self.coordinator = threading.Thread(target=coordinate, daemon=True)
        self.coordinator.start()

    def run_learning(self, seconds):
        try:
            return run(self.home, max_seconds=seconds)
        except Exception as exc:
            logs = "\n".join(
                str(path.relative_to(self.root))
                + ":\n"
                + path.read_text(errors="replace")[-6000:]
                for path in sorted(self.root.rglob("*.log"))
            )
            handoffs = "\n".join(
                str(path.relative_to(self.root)) + ":\n" + path.read_text()
                for path in self.home.glob(
                    "rounds/*/training/attempts/remote/dispatch/state.json"
                )
            )
            raise AssertionError(
                str(exc) + "\n" + repr(self.errors) + "\n" + handoffs + "\n" + logs
            ) from exc

    def assert_worker_results(self, count):
        self.assertFalse(self.errors, self.errors)
        self.assertEqual(len(self.requests), count)
        self.assertEqual(len(self.workers), count)
        self.assertEqual(
            {row["status"] for row in self.workers}, {"quarantined_not_promoted"}
        )
        with self.queue.connect() as db:
            jobs = db.execute("SELECT state,spec FROM jobs ORDER BY rowid").fetchall()
        self.assertEqual(len(jobs), count)
        self.assertEqual({row[0] for row in jobs}, {"completed"})
        return [json.loads(row[1]) for row in jobs]

    def test_real_failed_gate_keeps_result_uncommitted_and_does_not_requeue(self):
        self.setup_learning(rounds=1)
        self.start_independent_approver_and_worker(1)
        command(self.home, "run")
        result = self.run_learning(240 + STAGE_SECONDS)
        self.assert_worker_results(1)
        self.assertEqual(result["phase"], "awaiting_owner", result)
        self.assertEqual(result["rounds"], [])
        folder = self.home / result["current"]
        marker = read(folder / "worker-review.json")
        report = read(self.home / marker["assessment"])
        self.assertIs(report["passed"], False)
        self.assertTrue(report["lineage"]["families_complete"])
        self.assertEqual(report["baseline_kind"], "reference_bundle")
        self.assertFalse((self.home / "active.json").exists())
        # Read-only retry must retain the same concrete denied promotion.
        again = self.run_learning(60)
        self.assertEqual(again["phase"], "awaiting_owner")
        self.assert_worker_results(1)

    def test_two_real_generated_rounds_with_explicit_synthetic_continuation_decision(
        self,
    ):
        self.setup_learning(rounds=2)
        self.start_independent_approver_and_worker(2)
        command(self.home, "run")
        # Only this coordinator decision is synthetic. The worker, checkpoint,
        # lineage and independent Registry scores are all actually evaluated.
        with (
            patch("ugin.learner_dispatch._eligible", return_value=True),
            patch("ugin.learningplan.choose_rate", return_value=0.0007),
        ):
            result = self.run_learning(420 + 2 * STAGE_SECONDS)
        specs = self.assert_worker_results(2)
        self.assertEqual(result["phase"], "budget_complete", result)
        self.assertEqual(len(result["rounds"]), 2)
        self.assertTrue(all(spec["initialize_sha256"] for spec in specs))
        self.assertNotEqual(
            specs[0]["initialize_sha256"], specs[1]["initialize_sha256"]
        )
        self.assertEqual(specs[0]["training_settings"]["lr"], 0.0007)
        self.assertIsNotNone(specs[1]["training_settings"]["focus_domain"])
        self.assertFalse((self.home / "active.json").exists())
        self.assertFalse(list(self.home.rglob("active.json")))
        self.assertEqual(
            specs[1]["initialize_sha256"],
            file_digest(self.home / result["rounds"][0]["bundle"]),
        )
        for record, spec in zip(result["rounds"], specs, strict=True):
            report = read(self.home / record["worker_review"])
            self.assertEqual(
                file_digest(self.home / record["worker_review"]),
                record["worker_review_sha256"],
            )
            self.assertEqual(report["initializer_sha256"], spec["initialize_sha256"])
            self.assertEqual(report["training_sha256"], spec["data_sha256"])
            self.assertNotEqual(report["audit_sha256"], spec["data_sha256"])
            self.assertEqual(
                report["settings"],
                checkpoint_settings(
                    spec["training_settings"], spec["batch"], spec["accumulate"]
                ),
            )
            self.assertEqual(report["config"], spec["config"])
            self.assertTrue(report["lineage"]["families_complete"])
            self.assertEqual(report["baseline_kind"], "reference_bundle")
            self.assertGreaterEqual(report["candidate"]["examples"], 12)
        self.assertTrue(
            any(op.startswith("training.stage.") for _, op in self.rpc_calls)
        )
        self.assertTrue(
            any(op.startswith("training.result.") for _, op in self.rpc_calls)
        )


if __name__ == "__main__":
    unittest.main()

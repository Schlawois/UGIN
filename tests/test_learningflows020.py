import importlib.util
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import roundmemo

from ugin.common import Denied, rpc, serve
from ugin.dispatch_service import DispatchUSD
from ugin.learningflows import profile_at, research_rows, setup, tick
from ugin.learningplan import command, initialize, plan_at, run
from ugin.researchlab import ResearchLab
from ugin.security import build_manifest
from ugin.trainservice import digest, read

PROJECT = Path(__file__).resolve().parent.parent


class LearningWorkflowTests(unittest.TestCase):
    def setUp(self):
        roundmemo.enable(self)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.socket = self.root / "usd.sock"
        self.reference = self.root / "reference.json"
        self.reference.write_text(
            json.dumps(
                {
                    "provenance": "Owner integer sum reference, independent test fixture",
                    "cases": [
                        {
                            "family": f"list-length-{n}",
                            "input": list(range(n)),
                            "expected": n * (n - 1) // 2,
                            "wrong": [-1],
                        }
                        for n in range(1, 13)
                    ],
                },
                indent=2,
            )
        )
        self.workflow = self.root / "workflow.json"
        self.settings = {
            "schema": 1,
            "usd_socket": str(self.socket),
            "research_learning": True,
            "code": None,
            "architecture": None,
            "distributed": None,
        }
        self.workflow.write_text(json.dumps(self.settings))

    def tearDown(self):
        self.temp.cleanup()

    def code_settings(self):
        baseline = self.root / "baseline.py"
        baseline.write_text("def solve(x):\n    return sum(x)\n")
        training = self.root / "training.json"
        training.write_text(
            json.dumps(
                {
                    "provenance": "Separate disclosed owner training examples",
                    "cases": [
                        {
                            "family": str(n % 3),
                            "input": [100 + n, 200 + n],
                            "expected": 300 + 2 * n,
                        }
                        for n in range(6)
                    ],
                }
            )
        )
        self.settings["code"] = {
            "baseline": str(baseline),
            "training": str(training),
            "ticket": "addition",
            "synthesize": True,
            "require_gain": True,
        }
        self.workflow.write_text(json.dumps(self.settings))
        return baseline, training

    def test_workflow_snapshots_are_immutable_and_source_edits_do_not_replace_them(
        self,
    ):
        baseline, training = self.code_settings()
        home = self.root / "home"
        home.mkdir()
        fingerprint = setup(home, self.workflow, self.reference)
        plan = {"workflow_sha256": fingerprint}
        original = profile_at(home, plan)
        self.assertEqual(original["code"]["training"], "code-training.json")
        self.assertEqual(original["code"]["baseline"], "baseline.py")
        baseline.write_text("def solve(x): return -1\n")
        training.write_text("{}")
        self.workflow.write_text("{}")
        self.assertEqual(profile_at(home, plan), original)
        (home / "workflow/code-training.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "workflow input changed"):
            profile_at(home, plan)
        (home / "workflow/profile.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "workflow profile changed"):
            profile_at(home, plan)

    def test_search_training_and_final_reference_must_have_disjoint_inputs(self):
        _, training = self.code_settings()
        value = read(training)
        final = read(self.reference)
        value["cases"][0]["input"] = final["cases"][0]["input"]
        value["cases"][0]["expected"] = final["cases"][0]["expected"]
        training.write_text(json.dumps(value))
        home = self.root / "overlap"
        home.mkdir()
        with self.assertRaisesRegex(ValueError, "must be disjoint"):
            setup(home, self.workflow, self.reference)
        self.assertFalse((home / "workflow/profile.json").exists())

    def test_finished_first_32_proposals_do_not_starve_later_research(self):
        home = self.root / "many-proposals"
        home.mkdir()
        fingerprint = setup(home, self.workflow, self.reference)
        (home / "state.json").write_text(json.dumps({"rounds": []}))
        (home / "config.json").write_text(json.dumps({"context": 256}))
        expected = {format(index, "032x") for index in range(1, 34)}
        for identifier in expected:
            folder = home / "research" / identifier
            folder.mkdir(parents=True)
            (folder / "proposal.json").write_text("{}")
        prepared = set()

        def prepare_fixture(target, research, identifier, reference, context):
            # This test isolates scheduler bookkeeping, not scientific validity
            # or permission enforcement; the real integration test covers both.
            prepared.add(identifier)
            target.mkdir(parents=True)
            (target / "profile.json").write_text("{}")
            (target / "state.json").write_text(json.dumps({"status": "prepared"}))

        def reject_fixture(target, socket, transport):
            state = {"status": "rejected"}
            (target / "state.json").write_text(json.dumps(state))
            return state

        with (
            patch("ugin.studyflow.prepare", side_effect=prepare_fixture),
            patch("ugin.studyflow.advance", side_effect=reject_fixture),
        ):
            for _ in range(3):
                tick(home, {"workflow_sha256": fingerprint})
        self.assertEqual(prepared, expected)

    @unittest.skipUnless(
        sys.platform == "linux" and importlib.util.find_spec("torch"),
        "Real resource-controlled Linux curriculum requires optional Torch",
    )
    def test_two_real_rounds_merge_new_field_only_after_independent_socket_usd_approval(
        self,
    ):
        from ugin.modelbundle import inspect_bundle

        config = self.root / "security-config"
        shutil.copytree(PROJECT / "config", config)
        build_manifest(config, [config / "core.json", config / "policy.json"])
        service = DispatchUSD(
            self.root / "service",
            config,
            brain_uid=os.getuid(),
            admin_uid=0,
            owner_uid=os.getuid(),
            suu_socket="unused",
            production=False,
        )
        stop = threading.Event()
        server_errors, calls = [], []

        def handler(uid, message):
            calls.append({"uid": uid, "op": message["op"], "params": message["params"]})
            return service.handle(uid, message)

        def serve_usd():
            try:
                serve(self.socket, handler, stop, mode=0o600)
            except Exception as exc:
                server_errors.append(exc)

        def admin(op, params=None):
            return service.handle(
                0, {"v": 1, "id": uuid.uuid4().hex, "op": op, "params": params or {}}
            )

        healthy = patch.object(service, "healthy", return_value={"integrity": True})
        # Explicit fixture limitation: actual RPC/SO_PEERCRED and USD approval,
        # but no installed production SÜU or separated system service identities.
        healthy.start()
        server = threading.Thread(target=serve_usd, daemon=True)
        server.start()
        approval_done = threading.Event()
        approval_errors, approval_observations = [], []
        approver = None
        try:
            deadline = time.monotonic() + 5
            while not self.socket.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(self.socket.exists(), server_errors)
            if os.getuid() != 0:
                with self.assertRaises(Denied):
                    rpc(self.socket, "admin.open")
            model_config = self.root / "model-config.json"
            model_config.write_text(
                json.dumps(
                    {
                        "width": 8,
                        "layers": 1,
                        "heads": 2,
                        "context": 256,
                        "expansion": 2,
                        "checkpoint_blocks": False,
                    }
                )
            )
            home = self.root / "learning"
            initialize(
                home,
                rounds=2,
                steps=1,
                max_level=0,
                config=model_config,
                strategy_mode="adaptive",
                meta_steps=1,
                explore=True,
                research_reference=self.reference,
                workflow=self.workflow,
            )
            plan = plan_at(home)
            self.assertNotEqual(
                digest(self.reference), digest(home / "research-reference.json")
            )
            lab = ResearchLab(home / "research")
            field = "Listensummen020"
            proposal = lab.submit(
                {
                    "field": field,
                    "hypothesis": "The supplied integer lists have their arithmetic sum.",
                    "solver": "def solve(x):\n    return sum(x)\n",
                    "verifier": "def verify(x, y):\n    return type(y) is int and y == sum(x)\n",
                },
                {"kind": "manual_regression_fixture_not_autonomous_discovery"},
            )
            review = lab.evaluate(proposal, home / "research-reference.json")
            self.assertEqual(review["status"], "supported_on_reference", review)
            self.assertEqual(research_rows(home, plan), ([], []))

            def independent_approval_during_first_training():
                try:
                    deadline = time.monotonic() + 60
                    while time.monotonic() < deadline and not stop.is_set():
                        state = read(home / "state.json")
                        current = state.get("current")
                        if (
                            current
                            and state["phase"] == "training"
                            and not state["rounds"]
                        ):
                            progress = home / current / "training/state.json"
                            training_state = (
                                read(progress) if progress.is_file() else {}
                            )
                            if training_state.get("child_pid"):
                                flow = home / "research-datasets" / proposal
                                flow_state = read(flow / "state.json")
                                self.assertEqual(
                                    flow_state["status"], "awaiting_approval"
                                )
                                self.assertEqual(research_rows(home, plan), ([], []))
                                first_rows = [
                                    json.loads(line)
                                    for line in (home / current / "source.jsonl")
                                    .read_text()
                                    .splitlines()
                                ]
                                self.assertFalse(
                                    any(row["domain"] == field for row in first_rows)
                                )
                                session = admin("admin.open")["session"]
                                pending = admin("admin.pending", {"session": session})
                                request = next(
                                    row
                                    for row in pending
                                    if row["id"] == flow_state["request"]
                                )
                                code = admin(
                                    "admin.challenge",
                                    {"session": session, "request": request["id"]},
                                )["code"]
                                approved = admin(
                                    "admin.confirm",
                                    {
                                        "session": session,
                                        "request": request["id"],
                                        "code": code,
                                        "digest": request["digest"],
                                    },
                                )
                                approval_observations.append(
                                    {
                                        "request": request["id"],
                                        "child_pid": training_state["child_pid"],
                                        "result": approved,
                                    }
                                )
                                approval_done.set()
                                return
                        time.sleep(0.01)
                    raise AssertionError(
                        "No independently approvable first live training round observed"
                    )
                except Exception as exc:
                    approval_errors.append(exc)
                    command(home, "stop")

            approver = threading.Thread(
                target=independent_approval_during_first_training, daemon=True
            )
            approver.start()
            command(home, "run")
            # Short rounds beat their start only by luck: the verdict is fixed.
            verdict = True, {"score": 1, "baseline_score": 0, "nll": 0.0, "baseline_nll": 0.0}
            with patch("ugin.learningplan.acceptance_of", return_value=verdict):
                result = run(home, max_seconds=300)  # each round also calibrates now
            self.assertFalse(approval_errors, approval_errors)
            self.assertTrue(approval_done.is_set())
            self.assertEqual(result["phase"], "budget_complete", result)
            self.assertEqual(len(result["rounds"]), 2)
            first = (home / result["rounds"][0]["bundle"]).parent.parent
            second = (home / result["rounds"][1]["bundle"]).parent.parent
            first_meta, second_meta = (
                read(first / "round.json"),
                read(second / "round.json"),
            )
            self.assertEqual(first_meta["research_approvals"], [])
            self.assertEqual(len(second_meta["research_approvals"]), 1)
            self.assertEqual(
                second_meta["research_approvals"][0]["request"],
                approval_observations[0]["request"],
            )
            self.assertNotEqual(first_meta["data_sha256"], second_meta["data_sha256"])
            with sqlite3.connect(first / "data.sqlite") as db:
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM samples WHERE domain=?", (field,)
                    ).fetchone()[0],
                    0,
                )
            with sqlite3.connect(second / "data.sqlite") as db:
                added = db.execute(
                    "SELECT question,answer,provenance,license FROM samples WHERE domain=?",
                    (field,),
                ).fetchall()
                self.assertEqual(len(added), 12)
                self.assertTrue(
                    all(row[0].startswith(field + " | Eingabe: ") for row in added)
                )
                self.assertTrue(all(proposal in row[2] for row in added))
                self.assertEqual(
                    {row[3] for row in added}, {"Owner-approved research observations"}
                )
            first_bundle = inspect_bundle(home / result["rounds"][0]["bundle"])[0]
            second_bundle = inspect_bundle(home / result["rounds"][1]["bundle"])[0]
            self.assertEqual(
                first_bundle["training_history"], [first_meta["data_sha256"]]
            )
            self.assertEqual(
                second_bundle["training_history"],
                [first_meta["data_sha256"], second_meta["data_sha256"]],
            )
            self.assertTrue(second_bundle["history_complete"])
            self.assertEqual(second_bundle["lineage"]["datasets"], 2)
            requests = [call for call in calls if call["op"] == "request"]
            self.assertEqual(len(requests), 1)
            self.assertEqual(requests[0]["params"]["action"], "dataset.approve")
            self.assertEqual(requests[0]["uid"], os.getuid())
            self.assertFalse(any(call["op"] == "admin.confirm" for call in calls))
            rows, approvals = research_rows(home, plan)
            self.assertEqual(len(rows), 12)
            self.assertEqual(len(approvals), 1)
            # A previously approved local snapshot cannot bypass live revocation.
            dataset = (
                service.root
                / "usd/datasets"
                / (approval_observations[0]["request"] + ".json")
            )
            revoked = read(dataset)
            revoked["status"] = "revoked"
            dataset.write_text(json.dumps(revoked))
            with self.assertRaises(Denied):
                research_rows(home, plan)
        finally:
            stop.set()
            if approver:
                approver.join(timeout=2)
            server.join(timeout=3)
            healthy.stop()
            service.approvals.db.close()
        self.assertFalse(server.is_alive())
        self.assertFalse(server_errors, server_errors)


if __name__ == "__main__":
    unittest.main()

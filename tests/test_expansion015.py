import importlib.util
import json
import shutil
import tempfile
import unittest
import uuid
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from ugin.common import Denied
from ugin.research_goals import GoalPolicy
from ugin.semantic import SemanticMemory
from ugin.store import Store

PROJECT = Path(__file__).resolve().parent.parent


class MemoryGoalTests(unittest.TestCase):
    def test_persistent_retrieval_and_deletion(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "memory.sqlite")
            memory = SemanticMemory(store)
            note = memory.add("Mein Tablet heißt Aurora und verwendet Windows.")
            memory.add("Hunde und Katzen sind Tiere.")
            self.assertEqual(memory.search("Wie heißt mein Tablet?")[0]["id"], note)
            store.db.close()
            store = Store(Path(tmp) / "memory.sqlite")
            memory = SemanticMemory(store)
            second = SemanticMemory(store)
            self.assertEqual(second.search("Aurora")[0]["source"], "owner assertion")
            second.forget(note)
            self.assertEqual(second.search("Aurora"), [])
            memory.add("Mein Laptop heißt Vega.")
            self.assertEqual(
                second.search("Vega")[0]["text"], "Mein Laptop heißt Vega."
            )
            store.db.close()

    def test_dispatch_extension_is_not_model_editable(self):
        from ugin.release import module_experiment
        with self.assertRaises(Denied):
            module_experiment("dispatch_service", "print('replacement')")

    def test_goal_selection_learns_but_cannot_invent_authority(self):
        policy = GoalPolicy(["maze:3", "switch:4"])
        self.assertEqual(policy.choose(), "maze:3")
        policy.observe("maze:3", 6, 6)
        self.assertEqual(policy.choose(), "switch:4")
        policy.observe("switch:4", 0, 6)
        self.assertEqual(policy.choose(), "switch:4")
        with self.assertRaises(ValueError):
            policy.observe("upload private files", 1, 1)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional training dependency")
class ArchitectureDispatchTests(unittest.TestCase):
    def setUp(self):
        from ugin.modelcore import ModelConfig

        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = self.root / "config"
        shutil.copytree(PROJECT / "config", self.config)
        self.cfg = ModelConfig(
            width=16, layers=1, heads=2, context=256, checkpoint_blocks=False
        )
        self.cfgpath = self.root / "model.json"
        self.cfgpath.write_text(json.dumps(asdict(self.cfg)))

    def tearDown(self):
        self.temp.cleanup()

    def test_architecture_dimensions_and_provenance(self):
        import torch
        from ugin.architecture import reshape
        from ugin.modelcore import Model, ModelConfig

        torch.set_num_threads(1)
        model = Model(self.cfg)
        model.training_history, model.history_complete = ["a" * 64], True
        target = ModelConfig(width=24, layers=2, heads=3, context=128, expansion=4)
        changed, report = reshape(model, target)
        self.assertEqual(changed(torch.tensor([[256, 12]])).shape, (1, 2, 259))
        self.assertEqual(changed.training_history, model.training_history)
        self.assertFalse(report["behavior_preserved"])
        with self.assertRaises(ValueError):
            reshape(model, target, max_parameters=1)

    def setup_service(self):
        from ugin.dispatch_service import DispatchUSD, stage
        from ugin.modeldata import prepare
        from ugin.modelnet import Queue

        data = self.root / "data.sqlite"
        prepare(PROJECT / "config/model/demo.jsonl", data, 256)
        service = DispatchUSD(
            self.root / "state",
            self.config,
            brain_uid=10001,
            admin_uid=0,
            suu_socket="none",
            owner_uid=20002,
        )
        queue = Queue(service.root / "usd" / "distributed")
        queue.add_worker("windows", self.root / "worker.json")
        queue.add_worker("other", self.root / "other.json")
        params = stage(self.config, data, self.cfgpath, "windows", 1)
        return service, queue, params

    def call(self, service, uid, operation, params=None):
        return service.handle(
            uid, dict(v=1, id=uuid.uuid4().hex, op=operation, params=params or {})
        )

    def test_usd_one_time_approval_binds_worker_and_payload(self):
        service, queue, params = self.setup_service()
        with patch.object(service, "healthy", return_value={"integrity": True}):
            request = self.call(
                service,
                10001,
                "request",
                {"action": "training.dispatch", "params": params},
            )["request"]
            self.assertIsNone(queue.claim("windows"))
            session = self.call(service, 0, "admin.open")["session"]
            pending = self.call(service, 0, "admin.pending", {"session": session})[0]
            self.assertEqual(pending["effects"]["recipient_worker"], "windows")
            code = self.call(
                service, 0, "admin.challenge", {"session": session, "request": request}
            )["code"]
            confirmation = dict(
                session=session, request=request, code=code, digest=pending["digest"]
            )
            result = self.call(service, 0, "admin.confirm", confirmation)
            self.assertEqual(result["status"], "queued_for_approved_worker")
            self.assertIsNone(queue.claim("other"))
            self.assertEqual(queue.claim("windows")["id"], result["job"])
            with self.assertRaises(Denied):
                self.call(service, 0, "admin.confirm", confirmation)
            self.assertFalse((self.config / "runtime/active.json").exists())
            # Exercise the approved queue item through the real HTTP worker path on Linux.
            import threading

            from ugin.modelnet import Client, make_server, work_once

            with queue.connect() as db:
                db.execute("UPDATE jobs SET deadline=0 WHERE id=?", (result["job"],))
            server = make_server(queue, "127.0.0.1", 0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                client = Client(
                    f"http://127.0.0.1:{server.server_port}",
                    json.loads((self.root / "worker.json").read_text()),
                )
                outcome = work_once(self.root / "remote", client, max_steps=1)
                self.assertEqual(outcome["status"], "quarantined_not_promoted")
                self.assertIsNone(client.request("/claim"))
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_dispatch_expiry_and_changed_manifest_never_queue(self):
        service, queue, params = self.setup_service()
        with patch.object(service, "healthy", return_value={"integrity": True}):
            request = self.call(
                service,
                10001,
                "request",
                {"action": "training.dispatch", "params": params},
            )["request"]
            service.approvals.db.execute(
                "UPDATE requests SET expires=0 WHERE id=?", (request,)
            )
            session = self.call(service, 0, "admin.open")["session"]
            with self.assertRaises(Denied):
                self.call(
                    service,
                    0,
                    "admin.challenge",
                    {"session": session, "request": request},
                )
            params["manifest"]["worker"] = "other"
            with self.assertRaises(Denied):
                service.validate_action("training.dispatch", params)
        self.assertIsNone(queue.claim("windows"))
        self.assertIsNone(queue.claim("other"))

    def test_changed_payload_and_production_staging_rejected(self):
        service, queue, params = self.setup_service()
        (self.config / "dispatch" / params["job"] / "data.sqlite").write_bytes(
            b"changed"
        )
        with self.assertRaises(Denied):
            service.validate_action("training.dispatch", params)
        self.assertIsNone(queue.claim("windows"))
        service.production = True
        with self.assertRaises(Denied):
            service.validate_action("training.dispatch", params)

    def test_cli_service_tracks_its_actual_installation_instead_of_an_old_release(self):
        service, _, _ = self.setup_service()
        self.assertEqual(service.installation, PROJECT)


if __name__ == "__main__":
    unittest.main()

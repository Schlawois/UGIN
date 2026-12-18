"""A real approved HTTP worker must preserve the chosen learning settings."""

import importlib.util
import json
import threading
import unittest
from dataclasses import asdict
from unittest.mock import Mock, patch

import test_expansion015 as fixtures

from ugin.common import Denied
from ugin.cycle_dispatch import DistributedTraining
from ugin.dispatch_service import stage
from ugin.modelnet import Client, make_server, work_once
from ugin.trainsettings import (
    DEFAULTS,
    checkpoint_settings,
    validate,
    validate_checkpoint_settings,
)


class SettingsBoundsTests(unittest.TestCase):
    def test_invalid_or_ambiguous_settings_fail_closed(self):
        self.assertEqual(validate(DEFAULTS), DEFAULTS)
        invalid = [
            ("lr", float("nan")),
            ("lr", True),
            ("lr", 10**300),
            ("seed", -1),
            ("seed", True),
            ("warmup", 1000001),
            ("precision", "arbitrary"),
            ("focus_domain", ""),
            ("focus_domain", "x\ncommand"),
        ]
        for key, value in invalid:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate(DEFAULTS | {key: value})
        with self.assertRaises(ValueError):
            validate({"lr": 0.001})
        with self.assertRaises(ValueError):
            validate(DEFAULTS | {"code": "print('no')"})
        with self.assertRaises(ValueError):
            checkpoint_settings(batch=65)
        with self.assertRaises(ValueError):
            validate_checkpoint_settings(checkpoint_settings() | {"focus_domain": None})


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional training dependency")
class SettingsDispatchTests(unittest.TestCase):
    setUp = fixtures.ArchitectureDispatchTests.setUp
    tearDown = fixtures.ArchitectureDispatchTests.tearDown
    setup_service = fixtures.ArchitectureDispatchTests.setup_service
    call = fixtures.ArchitectureDispatchTests.call

    def test_custom_settings_survive_approval_real_worker_and_independent_review(self):
        from test_lineage020 import LongLineageTests

        from ugin.modeldeploy import Registry
        from ugin.modeltrain import load_checkpoint

        service, queue, _ = self.setup_service()
        settings = {
            "lr": 0.001,
            "focus_domain": "Mathematik",
            "seed": 99,
            "warmup": 3,
            "precision": "float32",
        }
        expected = checkpoint_settings(settings, batch=1, accumulate=2)
        attempt = self.root / "attempt"
        attempt.mkdir()
        bridge = DistributedTraining(
            self.config,
            service.root / "usd/distributed",
            "windows",
            "test",
            lambda socket, op, params: self.call(service, 10001, op, params),
        )
        args = ["ugin.modeltrain", "train"]
        options = {
            "config": self.cfgpath,
            "data": self.root / "data.sqlite",
            "output": attempt / "training",
            "steps": 1,
            "batch": 1,
            "accumulate": 2,
            **{key.replace("_", "-"): value for key, value in settings.items()},
        }
        for key, value in options.items():
            args.extend(["--" + key, str(value)])
        server = make_server(queue, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.object(service, "healthy", return_value={}):
                self.assertFalse(bridge(args, attempt, self.root / "STOP"))
                handoff = json.loads((attempt / "dispatch/state.json").read_text())
                self.assertEqual(
                    handoff["params"]["manifest"]["training_settings"], settings
                )
                changed = args.copy()
                changed[changed.index("--lr") + 1] = "0.002"
                with self.assertRaisesRegex(ValueError, "settings changed"):
                    bridge(changed, attempt, self.root / "STOP")
                session = self.call(service, 0, "admin.open")["session"]
                pending = self.call(service, 0, "admin.pending", {"session": session})[
                    0
                ]
                self.assertEqual(pending["effects"]["training_settings"], expected)
                code = self.call(
                    service,
                    0,
                    "admin.challenge",
                    {
                        "session": session,
                        "request": handoff["request"],
                    },
                )["code"]
                self.call(
                    service,
                    0,
                    "admin.confirm",
                    {
                        "session": session,
                        "request": handoff["request"],
                        "code": code,
                        "digest": pending["digest"],
                    },
                )
                client = Client(
                    f"http://127.0.0.1:{server.server_port}",
                    json.loads((self.root / "worker.json").read_text()),
                )
                result = work_once(self.root / "worker", client, max_steps=1)
                self.assertEqual(result["status"], "quarantined_not_promoted")
                self.assertTrue(bridge(args, attempt, self.root / "STOP"))
            checkpoint = attempt / "training/step-000000001.pt"
            _, state = load_checkpoint(checkpoint, "cpu")
            self.assertEqual(state["settings"], expected)
            with queue.connect() as db:
                spec = json.loads(db.execute("SELECT spec FROM jobs").fetchone()[0])
            self.assertEqual(spec["training_settings"], settings)
            audit, _ = LongLineageTests.data(self, "unseen-audit")
            registry = Registry(self.root / "registry")
            review_args = {
                "baseline": fixtures.PROJECT / "ugin/textseed/model.npz",
                "expected_config": asdict(self.cfg),
                "expected_steps": 1,
                "limit": 24,
                "seconds": 60,
            }
            with self.assertRaisesRegex(RuntimeError, "approved training settings"):
                registry.assess(
                    checkpoint,
                    self.root / "data.sqlite",
                    audit,
                    expected_settings=expected | {"seed": 100},
                    **review_args,
                )
            report = registry.assess(
                checkpoint,
                self.root / "data.sqlite",
                audit,
                expected_settings=expected,
                **review_args,
            )
            self.assertEqual(report["settings"], expected)
            self.assertFalse((registry.root / "active.json").exists())
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_legacy_manifests_unchanged_and_setting_injection_rejected(self):
        service, queue, params = self.setup_service()
        self.assertNotIn("training_settings", params["manifest"])
        job = queue.submit(self.root / "data.sqlite", asdict(self.cfg), 1)
        with queue.connect() as db:
            spec = json.loads(
                db.execute("SELECT spec FROM jobs WHERE id=?", (job,)).fetchone()[0]
            )
        self.assertNotIn("training_settings", spec)
        with self.assertRaisesRegex(ValueError, "USD approval"):
            queue.submit(
                self.root / "data.sqlite",
                asdict(self.cfg),
                1,
                approved_payload=params["manifest"],
                training_settings=DEFAULTS,
            )
        custom = stage(
            self.config,
            self.root / "data.sqlite",
            self.cfgpath,
            "windows",
            1,
            training_settings=DEFAULTS,
        )
        custom["manifest"]["training_settings"]["lr"] = 0.001
        with self.assertRaisesRegex(Denied, "displayed approval"):
            service.dispatch_inputs(custom)
        client = Mock()
        client.request.return_value = {"training_settings": DEFAULTS | {"seed": -1}}
        with self.assertRaisesRegex(ValueError, "seed"):
            work_once(self.root / "bad-worker", client)
        self.assertFalse((self.root / "bad-worker").exists())


if __name__ == "__main__":
    unittest.main()

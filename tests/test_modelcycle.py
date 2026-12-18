import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from ugin.modelcycle import command, create, run
from ugin.modeldata import file_digest, prepare

PROJECT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(
    importlib.util.find_spec("torch"), "Optional training dependency not installed"
)
class CycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = self.root / "config.json"
        self.config.write_text(
            json.dumps(
                {
                    "width": 16,
                    "layers": 1,
                    "heads": 2,
                    "context": 256,
                    "expansion": 3,
                    "checkpoint_blocks": False,
                }
            )
        )
        self.source = self.root / "base.jsonl"
        self.source.write_text((PROJECT / "config/model/demo.jsonl").read_text())
        source = self.root / "audit.jsonl"
        source.write_text(
            "".join(
                json.dumps(
                    {
                        "domain": domain,
                        "question": f"audit {domain} {n}?",
                        "answer": "ja",
                        "family": f"independent-audit-{n}",
                        "provenance": "test",
                        "license": "local",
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
                for n in range(40)
            )
        )
        self.audit = self.root / "audit.sqlite"
        prepare(source, self.audit, 256)
        self.lab, self.registry = self.root / "lab", self.root / "registry"
        self.calls = []

    def tearDown(self):
        self.temp.cleanup()

    def setup_lab(self, rounds=2):
        create(
            self.lab,
            self.config,
            self.source,
            self.audit,
            PROJECT / "ugin/textseed/model.npz",
            rounds=rounds,
            steps=1,
            count=30,
            seconds=120,
        )

    def fake(self, args, log, stop, seconds):
        self.calls.append(args)
        if args[0] == "ugin.modeltrain":
            folder = Path(args[args.index("--output") + 1])
            folder.mkdir()
            (folder / "step-000000001.pt").write_bytes(
                f"fixture-only-{len(self.calls)}".encode()
            )
        elif args[0] == "ugin.modelworld":
            Path(args[args.index("--output") + 1]).write_text("{}")
        else:
            review = f"{len(self.calls):032x}"
            bundle = self.registry / "reviews" / review / "model.npz"
            bundle.parent.mkdir(parents=True, exist_ok=True)
            bundle.write_bytes(b"fixture-only-no-neural-evidence")
            initializer = (
                Path(args[args.index("--initializer-bundle") + 1])
                if "--initializer-bundle" in args
                else None
            )
            settings = json.loads(
                Path(args[args.index("--expected-settings") + 1]).read_text()
            )
            Path(log).write_text(
                json.dumps(
                    {
                        "review": review,
                        "bundle_sha256": file_digest(bundle),
                        "initializer_sha256": file_digest(initializer)
                        if initializer
                        else None,
                        "settings": settings,
                        "lineage": {"families_complete": True},
                        "passed": False,
                        "config": json.loads(self.config.read_text()),
                        "steps": 1,
                    }
                )
            )

    def test_bounded_rounds_resume_and_provenance(self):
        self.setup_lab()
        result = run(self.lab, self.registry, self.fake)
        self.assertEqual(result["status"], "budget_complete")
        self.assertEqual(len(result["rounds"]), 2)
        training = [a for a in self.calls if a[0] == "ugin.modeltrain"]
        self.assertNotIn("--initialize", training[0])
        self.assertIn("--initialize-bundle", training[1])
        audits = [a for a in self.calls if a[0] == "ugin.modeldeploy"]
        self.assertNotIn("--prior-training-data", audits[1])
        self.assertIn("--initializer-bundle", audits[1])
        self.assertIn("--expected-settings", audits[0])
        self.assertFalse((self.registry / "active.json").exists())
        calls = len(self.calls)
        run(self.lab, self.registry, self.fake)
        self.assertEqual(len(self.calls), calls)
        from ugin.knowledge import Knowledge
        from ugin.store import Store

        memory = Store(self.lab / "learning-memory.sqlite")
        try:
            claims = Knowledge(memory).lookup(
                "Kandidat " + result["rounds"][0]["checkpoint_sha256"], "Laborprüfung"
            )["claims"]
            self.assertEqual(len(claims), 1)
            self.assertFalse(json.loads(claims[0]["value"])["passed"])
            self.assertTrue(claims[0]["source"].startswith("assessment-sha256:"))
        finally:
            memory.db.close()
        (self.lab / result["rounds"][0]["checkpoint"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            run(self.lab, self.registry, self.fake)

    def test_stop_retry_and_pending_owner(self):
        self.setup_lab()
        (self.lab / "STOP").touch()
        with self.assertRaises(InterruptedError):
            run(self.lab, self.registry, self.fake)
        self.assertFalse(self.calls)
        (self.lab / "STOP").unlink()

        def passing(args, log, stop, seconds):
            self.fake(args, log, stop, seconds)
            if args[0] == "ugin.modeldeploy":
                report = json.loads(Path(log).read_text())
                report.update(review="b" * 32, passed=True)
                Path(log).write_text(json.dumps(report))

        result = run(self.lab, self.registry, passing)
        self.assertEqual(result["status"], "awaiting_owner")
        self.assertEqual(len(result["rounds"]), 1)
        calls = len(self.calls)
        run(self.lab, self.registry, passing)
        self.assertEqual(len(self.calls), calls)
        self.assertFalse((self.registry / "active.json").exists())

    def test_failure_keeps_round_uncommitted_and_retry_uses_new_attempt(self):
        self.setup_lab(rounds=1)

        def fail(*args):
            raise RuntimeError("interrupted fixture")

        with self.assertRaises(RuntimeError):
            run(self.lab, self.registry, fail)
        state = json.loads((self.lab / "state.json").read_text())
        self.assertEqual(state["rounds"], [])
        self.assertEqual(state["status"], "failed")
        result = run(self.lab, self.registry, self.fake)
        self.assertEqual(len(result["rounds"]), 1)
        self.assertEqual(len(list(self.lab.glob("round-*"))), 2)

    def test_audit_overlap_is_rejected_before_training(self):
        self.source.write_text((self.root / "audit.jsonl").read_text())
        self.setup_lab(rounds=1)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            run(self.lab, self.registry, self.fake)
        self.assertFalse(self.calls)

    def test_process_deadline_and_owner_stop(self):
        import threading

        args = ["timeit", "-n", "1", "-r", "1", "-s", "import time", "time.sleep(30)"]
        marker = self.root / "STOP"
        with self.assertRaises(TimeoutError):
            command(args, self.root / "timeout.log", marker, 0.2)
        timer = threading.Timer(0.2, marker.touch)
        timer.start()
        try:
            with self.assertRaises(InterruptedError):
                command(args, self.root / "stopped.log", marker, 5)
        finally:
            timer.join()

    def test_adaptive_goal_is_recorded_from_measured_world_report(self):
        self.setup_lab(rounds=1)
        plan = json.loads((self.lab / "plan.json").read_text())
        plan["adaptive_goals"] = True
        (self.lab / "plan.json").write_text(json.dumps(plan))

        def measured(args, log, stop, seconds):
            self.fake(args, log, stop, seconds)
            if args[0] == "ugin.modelworld":
                Path(args[args.index("--output") + 1]).write_text(
                    json.dumps({"solved": 1, "examples": 6})
                )

        result = run(self.lab, self.registry, measured)
        self.assertEqual(result["rounds"][0]["goal"], "maze:3")
        self.assertEqual(
            result["rounds"][0]["goal_outcome"], {"solved": 1, "examples": 6}
        )

    def test_real_one_round_training_world_audit_and_rejection(self):
        self.setup_lab(rounds=1)
        result = run(self.lab, self.registry)
        self.assertEqual(result["status"], "budget_complete")
        self.assertFalse(result["rounds"][0]["passed"])
        self.assertFalse((self.registry / "active.json").exists())
        folder = self.lab / result["current"]
        for kind in ("maze", "switch"):
            report = json.loads((folder / f"{kind}-failures.json").read_text())
            self.assertEqual(report["examples"], 6)
            self.assertEqual(len(report["records"]), 6)


if __name__ == "__main__":
    unittest.main()

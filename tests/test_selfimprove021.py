"""Self-improvement cycle: bounds, hypotheses, decision rule, rollback, recovery.

The logic tests use hand-made measurement records. The integration test runs a
real but very short cycle; it checks the mechanics, not that an improvement
happens (that is measured separately, see docs/SELBSTVERBESSERUNG-021.md).
"""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from ugin import selfimprove as si


def summary(nll, seeds, domains, exact=0):
    return {
        "nll": nll,
        "nll_per_seed": seeds,
        "exact": exact,
        "examples": 100,
        "domains": {d: {"nll": v, "exact": 0, "examples": 10} for d, v in domains.items()},
    }


class ProcedureBoundsTests(unittest.TestCase):
    def test_bounds_and_fixed_fields(self):
        si.validate_procedure(copy.deepcopy(si.DEFAULT_PROCEDURE))
        for path, value in (
            ("training.lr", 0.5),
            ("training.warmup", -1),
            ("model.width", 1024),
            ("model.layers", 9),
        ):
            p = copy.deepcopy(si.DEFAULT_PROCEDURE)
            section, key = path.split(".")
            p[section][key] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                si.validate_procedure(p)
        p = copy.deepcopy(si.DEFAULT_PROCEDURE)
        p["training"]["steps"] = 10**6  # step budget belongs to the owner
        with self.assertRaises(ValueError):
            si.validate_procedure(p)
        p = copy.deepcopy(si.DEFAULT_PROCEDURE)
        p["resources"] = {"ram_fraction": 1.0}
        with self.assertRaises(ValueError):
            si.validate_procedure(p)


class HypothesisTests(unittest.TestCase):
    diagnosis = {
        "findings": [
            {"weakness": "underfitting", "evidence": "still falling"},
            {"weakness": "weak_domain", "domain": "Logik", "evidence": "highest"},
        ]
    }

    def test_diagnosis_drives_bounded_proposals(self):
        proposals = si.propose(self.diagnosis, si.DEFAULT_PROCEDURE, [], limit=8)
        kinds = [p["kind"] for p in proposals]
        self.assertEqual(
            kinds, ["lr_up", "depth_up", "capacity_up", "warmup_down", "focus"]
        )
        # The default limit keeps four per cycle.
        self.assertEqual(len(si.propose(self.diagnosis, si.DEFAULT_PROCEDURE, [])), 4)
        for p in proposals:
            si.validate_procedure(p["procedure"])
            self.assertNotEqual(p["procedure"], si.DEFAULT_PROCEDURE)
        focus = proposals[-1]["procedure"]["training"]["focus_domain"]
        self.assertEqual(focus, "Logik")

    def test_refuted_variants_are_skipped_and_priors_reorder(self):
        proposals = si.propose(self.diagnosis, si.DEFAULT_PROCEDURE, [])
        parent = si.procedure_id(si.DEFAULT_PROCEDURE)
        history = [
            {"event": "experiment", "kind": "lr_up", "parent_id": parent,
             "candidate_id": proposals[0]["candidate_id"], "accepted": False,
             "relative_validation_gain": -0.2},
            {"event": "experiment", "kind": "focus", "parent_id": "other",
             "candidate_id": "x", "accepted": True, "relative_validation_gain": 0.1},
        ]
        again = si.propose(self.diagnosis, si.DEFAULT_PROCEDURE, history)
        self.assertNotIn("lr_up", [p["kind"] for p in again])
        self.assertEqual(again[0]["kind"], "focus")
        # A known worse ancestor procedure is not proposed again.
        older = copy.deepcopy(si.DEFAULT_PROCEDURE)
        older["model"]["width"] = 128
        kinds = [p["kind"] for p in si.propose(self.diagnosis, si.DEFAULT_PROCEDURE, [],
                                               ancestors=[older])]
        self.assertNotIn("capacity_up", kinds)

    def test_resource_limited_experiment_is_not_refuted(self):
        # Decision 14: a run stopped by the RAM limit says nothing about the idea.
        proposals = si.propose(self.diagnosis, si.DEFAULT_PROCEDURE, [])
        parent = si.procedure_id(si.DEFAULT_PROCEDURE)
        record = {"event": "experiment", "kind": proposals[0]["kind"], "parent_id": parent,
                  "candidate_id": proposals[0]["candidate_id"], "accepted": False,
                  "failed": True, "resource_limited": True,
                  "failures": ["resource_limited: memory_oom: killed at the RAM budget"]}
        again = si.propose(self.diagnosis, si.DEFAULT_PROCEDURE, [record])
        self.assertIn(proposals[0]["candidate_id"], [p["candidate_id"] for p in again])
        record.pop("resource_limited")
        record["failures"] = ["RuntimeError: Learning task failed"]
        again = si.propose(self.diagnosis, si.DEFAULT_PROCEDURE, [record])
        self.assertNotIn(proposals[0]["candidate_id"], [p["candidate_id"] for p in again])


class CompositionTests(unittest.TestCase):
    diagnosis = HypothesisTests.diagnosis

    def tried(self, kind, change, gain, candidate="c"):
        return {"event": "experiment", "kind": kind, "change": change, "accepted": False,
                "parent_id": si.procedure_id(si.DEFAULT_PROCEDURE),
                "candidate_id": candidate, "relative_validation_gain": gain}

    def test_two_changes_that_helped_too_little_are_combined(self):
        single = {p["kind"]: p for p in si.propose(self.diagnosis, si.DEFAULT_PROCEDURE, [],
                                                   limit=8)}
        history = [
            self.tried(k, single[k]["change"], g, single[k]["candidate_id"])
            for k, g in (("lr_up", 0.012), ("warmup_down", 0.008), ("capacity_up", -0.05))
        ]
        again = si.propose(self.diagnosis, si.DEFAULT_PROCEDURE, history)
        combined = [p for p in again if p["kind"] == "combine"]
        self.assertEqual(len(combined), 1)
        self.assertEqual(combined[0]["change"],
                         single["lr_up"]["change"] | single["warmup_down"]["change"])
        self.assertIn("lr_up (+1.2%)", combined[0]["rationale"])
        si.validate_procedure(combined[0]["procedure"])
        # The tried single changes are not repeated.
        self.assertFalse({"lr_up", "warmup_down", "capacity_up"} & {p["kind"] for p in again})

    def test_next_pair_is_tried_once_a_combination_was_refuted(self):
        single = {p["kind"]: p for p in si.propose(self.diagnosis, si.DEFAULT_PROCEDURE, [],
                                                   limit=8)}
        history = [
            self.tried(k, single[k]["change"], g, single[k]["candidate_id"])
            for k, g in (("lr_up", 0.012), ("warmup_down", 0.008), ("capacity_up", 0.005))
        ]
        first = [p for p in si.propose(self.diagnosis, si.DEFAULT_PROCEDURE, history)
                 if p["kind"] == "combine"][0]
        history.append(self.tried("combine", first["change"], -0.02, first["candidate_id"]))
        again = [p for p in si.propose(self.diagnosis, si.DEFAULT_PROCEDURE, history)
                 if p["kind"] == "combine"]
        self.assertEqual(len(again), 1)
        self.assertEqual(again[0]["change"],
                         single["lr_up"]["change"] | single["capacity_up"]["change"])

    def test_no_combination_without_two_independent_gains(self):
        lr_up = self.tried("lr_up", {"training.lr": 0.0009}, 0.012)
        for history in ([lr_up],
                        [lr_up, self.tried("lr_down", {"training.lr": 0.0001}, 0.01)],
                        [lr_up, self.tried("warmup_down", {"training.warmup": 12}, -0.01)]):
            kinds = [p["kind"] for p in si.propose(self.diagnosis, si.DEFAULT_PROCEDURE,
                                                   history, limit=8)]
            self.assertNotIn("combine", kinds)


class DecisionRuleTests(unittest.TestCase):
    reference = summary(2.0, [2.0, 2.1, 1.9], {"A": 2.0, "B": 2.0})

    def test_accepts_consistent_gain(self):
        result = si.compare(self.reference, summary(1.8, [1.8, 1.9, 1.7], {"A": 1.8, "B": 1.9}))
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["relative_nll_gain"], 0.1)

    def test_rejects_small_inconsistent_or_forgetting_changes(self):
        cases = {
            "too small": summary(1.99, [1.99, 2.09, 1.89], {"A": 1.99, "B": 1.99}),
            "one seed worse": summary(1.8, [1.6, 2.2, 1.6], {"A": 1.8, "B": 1.8}),
            "forgets B": summary(1.8, [1.8, 1.9, 1.7], {"A": 1.4, "B": 2.2}),
        }
        for name, candidate in cases.items():
            with self.subTest(name):
                self.assertFalse(si.compare(self.reference, candidate)["passed"])
        lower_exact = summary(1.8, [1.8, 1.9, 1.7], {"A": 1.8, "B": 1.8}, exact=0)
        self.assertFalse(si.compare(dict(self.reference, exact=5), lower_exact)["passed"])


class VersioningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.home = Path(self.temp.name)
        (self.home / "versions").mkdir()
        (self.home / "cycles").mkdir()
        si.write(self.home / "versions" / "v0000.json", {
            "version": 0, "procedure": si.DEFAULT_PROCEDURE, "parent": None,
            "status": "accepted"})
        si.write(self.home / "champion.json", {"version": 0})
        si.write(self.home / "request.json", {"desired": "run"})

    def tearDown(self):
        self.temp.cleanup()

    def provisional(self):
        p = copy.deepcopy(si.DEFAULT_PROCEDURE)
        p["training"]["lr"] = 0.0009
        si.write(self.home / "versions" / "v0001.json", {
            "version": 1, "procedure": p, "parent": 0, "status": "provisional",
            "hypothesis": "lr_up", "cycle": 1})
        si.write(self.home / "champion.json", {"version": 1})
        return p

    def test_crash_before_confirmation_rolls_back_on_restart(self):
        self.provisional()
        self.assertTrue(si.recover(self.home))
        self.assertEqual(si.champion(self.home)["version"], 0)
        self.assertEqual(si.read(self.home / "versions" / "v0001.json")["status"], "rolled_back")
        self.assertEqual(si.knowledge(self.home)[-1]["event"], "rollback")
        self.assertFalse(si.recover(self.home))

    def test_tampered_accepted_evidence_triggers_rollback(self):
        p = self.provisional()
        entry = si.read(self.home / "versions" / "v0001.json") | {"status": "accepted"}
        si.write(self.home / "versions" / "v0001.json", entry)
        seed = self.home / "cycles" / "c0001" / "candidates" / "abc" / "seed-1"
        seed.mkdir(parents=True)
        checkpoint = seed / "step.pt"
        checkpoint.write_bytes(b"weights")
        si.write(seed / "result.json", {
            "seed": 1, "checkpoint": str(checkpoint.relative_to(self.home)),
            "checkpoint_sha256": si.digest(checkpoint), "procedure_id": si.procedure_id(p)})
        si.write(self.home / "cycles" / "c0001" / "cycle.json",
                 {"decision": {"selected": "abc"}})
        self.assertTrue(si.verify(self.home)["verified"])
        checkpoint.write_bytes(b"tampered")
        self.assertFalse(si.verify(self.home)["verified"])
        self.assertEqual(si.champion(self.home)["version"], 0)

    def test_owner_rollback_and_status_survive_new_process_view(self):
        self.provisional()
        entry = si.read(self.home / "versions" / "v0001.json") | {"status": "accepted"}
        si.write(self.home / "versions" / "v0001.json", entry)
        self.assertEqual(si.status(self.home)["champion"], 1)
        si.rollback(self.home)
        self.assertEqual(si.status(self.home)["champion"], 0)
        with self.assertRaises(ValueError):
            si.rollback(self.home)


class FailedConfirmationRollbackTests(unittest.TestCase):
    """Decision logic with synthetic measurements (not a performance claim)."""

    def test_candidate_failing_fresh_seeds_is_rolled_back_automatically(self):
        from unittest.mock import patch

        def fake(home, folder, procedure, seed, splits, deadline, audit=None, pool=None):
            folder = Path(folder)
            folder.mkdir(parents=True, exist_ok=True)
            reference = procedure == si.DEFAULT_PROCEDURE
            confirming = "confirm" in folder.parts
            nll = 2.0 if reference else (2.5 if confirming else 1.5)
            evaluation = {
                "nll": nll + seed * 1e-3, "exact": 5 if reference else 9, "examples": 10,
                "domains": {d: {"nll": nll, "exact": 1, "examples": 5} for d in ("A", "B")},
            }
            result = {
                "seed": seed, "procedure_id": si.procedure_id(procedure),
                "curve": [4.0 - i * 0.01 for i in range(200)], "clipped_fraction": 0.0,
                "checkpoint": "none", "checkpoint_sha256": "0" * 64,
                "evaluations": {split: evaluation for split in splits},
            }
            si.write(folder / "result.json", result)
            return result

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "si"
            si.initialize(home, level=1, steps=10, seeds=(1, 2), confirm_seeds=(3, 4))
            with patch.object(si, "train_and_evaluate", fake):
                log = si.run_cycle(home, max_seconds=600)
            decision = log["decision"]
            self.assertTrue(decision["sealed"]["passed"])
            self.assertFalse(decision["confirmation"]["passed"])
            self.assertFalse(decision["accepted"])
            rolled = decision["rolled_back"]
            self.assertEqual(si.champion(home)["version"], 0)
            version = si.read(home / "versions" / f"v{rolled:04d}.json")
            self.assertEqual(version["status"], "rolled_back")
            self.assertEqual(version["rollback_reason"], "confirmation with fresh seeds failed")
            events = [r["event"] for r in si.knowledge(home)]
            self.assertIn("rollback", events)


def synthetic_runner(calls, candidate_nll=1.5, confirm_nll=1.5, stop_after=None):
    """Fake train_and_evaluate with synthetic measurements (not a performance claim)."""

    def fake(home, folder, procedure, seed, splits, deadline, audit=None, pool=None):
        folder = Path(folder)
        if stop_after is not None and len(calls) >= stop_after:
            raise si.Stopped("simulated owner stop")
        cached = folder / "result.json"
        if cached.exists() and all(x in si.read(cached)["evaluations"] for x in splits):
            return si.read(cached)
        if not cached.exists():
            calls.append(str(folder))  # a (synthetic) fresh training run
        folder.mkdir(parents=True, exist_ok=True)
        reference = procedure == si.DEFAULT_PROCEDURE
        nll = 2.0 if reference else (confirm_nll if "confirm" in folder.parts else candidate_nll)
        evaluation = {
            "nll": nll + seed * 1e-4, "exact": 5 if reference else 9, "examples": 10,
            "domains": {d: {"nll": nll, "exact": 1, "examples": 5} for d in ("A", "B")},
        }
        checkpoint = folder / "step.pt"
        checkpoint.write_bytes(f"{folder}".encode())
        result = {
            "seed": seed, "procedure_id": si.procedure_id(procedure),
            "curve": [4.0 - i * 0.01 for i in range(200)], "clipped_fraction": 0.0,
            "checkpoint": str(checkpoint.relative_to(Path(home))),
            "checkpoint_sha256": si.digest(checkpoint),
            "evaluations": {split: evaluation for split in splits},
        }
        si.write(folder / "result.json", result)
        return result

    return fake


class CycleMechanicsTests(unittest.TestCase):
    """Resume, fresh audit, per-cycle seeds and sealed evidence (synthetic runs)."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.home = Path(self.temp.name) / "si"
        si.initialize(self.home, level=1, steps=10, seeds=(1, 2), confirm_seeds=(3, 4))

    def tearDown(self):
        self.temp.cleanup()

    def test_fresh_audit_sets_are_unseen_and_disjoint_between_cycles(self):
        import sqlite3

        def families(path):
            with sqlite3.connect(path) as db:
                return {r[0] for r in db.execute("SELECT family FROM samples")}

        (self.home / "cycles" / "c0001").mkdir()
        (self.home / "cycles" / "c0002").mkdir()
        first = families(si.fresh_audit(self.home, 1))
        second = families(si.fresh_audit(self.home, 2))
        trained = families(self.home / "data.sqlite")
        self.assertTrue(first and second)
        self.assertFalse(first & trained)
        self.assertFalse(second & trained)
        self.assertFalse(first & second)
        self.assertEqual(si.read(self.home / "cycles" / "c0002" / "audit-info.json")["reused"], 0)

    def test_interrupted_audit_build_is_rebuilt(self):
        from unittest.mock import patch

        (self.home / "cycles" / "c0001").mkdir()
        with patch("ugin.modeldata.prepare", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                si.fresh_audit(self.home, 1)
        path = si.fresh_audit(self.home, 1)
        self.assertTrue(path and path.exists())
        self.assertEqual(si.read(self.home / "cycles" / "c0001" / "audit-info.json")["new"], 120)

    def test_audit_reuses_untrained_families_when_new_ones_run_out(self):
        import sqlite3

        from ugin.modeldata import split_for

        (self.home / "cycles" / "c0001").mkdir()
        with sqlite3.connect(si.fresh_audit(self.home, 1)) as db:
            first = {r[0] for r in db.execute("SELECT family FROM samples")}
        # Pretend every untrained family was audited already.
        si.write(self.home / "audit-families.json", ["x"] + sorted(
            f for f in self.untrained() if f not in first) + sorted(first))
        (self.home / "cycles" / "c0002").mkdir()
        with sqlite3.connect(si.fresh_audit(self.home, 2)) as db:
            second = {r[0] for r in db.execute("SELECT family FROM samples")}
        info = si.read(self.home / "cycles" / "c0002" / "audit-info.json")
        self.assertEqual((info["new"], info["reused"]), (0, info["families"]))
        self.assertTrue({f for f in second if split_for(f) == "sealed"})
        with sqlite3.connect(self.home / "data.sqlite") as db:
            trained = {r[0] for r in db.execute("SELECT family FROM samples")}
        self.assertFalse(second & trained)

    def untrained(self):
        import sqlite3

        from ugin.studydata import rows

        with sqlite3.connect(self.home / "data.sqlite") as db:
            trained = {r[0] for r in db.execute("SELECT family FROM samples")}
        return {r["family"] for level in range(2, 9) for r in rows(level)} - trained

    def test_without_untrained_families_the_cycle_finishes_without_acceptance(self):
        from unittest.mock import patch

        settings = si.read(self.home / "settings.json")
        si.write(self.home / "settings.json", settings | {"level": 8})  # curriculum end
        with patch.object(si, "train_and_evaluate", synthetic_runner([])):
            log = si.run_cycle(self.home, max_seconds=600)
        self.assertIn("unavailable", log["audit"])
        self.assertIn("finished", log)
        self.assertFalse(log["decision"]["accepted"])
        self.assertFalse(log["decision"]["fresh_audit"]["passed"])

    def test_version_numbers_ignore_evidence_seals(self):
        from unittest.mock import patch

        with patch.object(si, "train_and_evaluate", synthetic_runner([])):
            first = si.run_cycle(self.home, max_seconds=600)
        self.assertEqual(first["decision"]["version"], 1)
        self.assertTrue((self.home / "versions" / "v0001.evidence.json").exists())
        self.assertEqual([v["version"] for v in si.status(self.home)["versions"]], [0, 1])
        self.assertEqual(si._next_version(self.home), 2)  # the seal is no version

    def test_interrupted_cycle_resumes_and_reuses_finished_runs(self):
        from unittest.mock import patch

        calls = []
        with patch.object(si, "train_and_evaluate", synthetic_runner(calls, stop_after=3)):
            log = si.run_cycle(self.home, max_seconds=600)
        self.assertIn("stopped", log)
        done_before = list(calls)
        with patch.object(si, "train_and_evaluate", synthetic_runner(calls)):
            log = si.run_cycle(self.home, max_seconds=600)
        self.assertEqual(log["cycle"], 1)
        self.assertEqual(len(log["interruptions"]), 1)
        self.assertTrue(log["decision"]["accepted"])
        self.assertFalse(set(done_before) & set(calls[len(done_before):]))
        self.assertEqual(log["confirm_seeds"], [103, 104])
        self.assertTrue(log["decision"]["fresh_audit"]["passed"])

    def test_sealed_evidence_detects_changed_cycle_log(self):
        from unittest.mock import patch

        with patch.object(si, "train_and_evaluate", synthetic_runner([])):
            log = si.run_cycle(self.home, max_seconds=600)
        version = log["decision"]["version"]
        self.assertTrue(si.verify(self.home)["verified"])
        self.assertEqual(si.verify(self.home)["scope"], "sealed digests")
        cycle = self.home / "cycles" / "c0001" / "cycle.json"
        cycle.write_text(cycle.read_text().replace('"accepted": true', '"accepted": false'))
        result = si.verify(self.home)
        self.assertFalse(result["verified"])
        self.assertEqual(si.champion(self.home)["version"], 0)
        self.assertEqual(si.read(self.home / "versions" / f"v{version:04d}.json")["status"],
                         "rolled_back")

    def test_fresh_audit_regression_blocks_acceptance(self):
        from unittest.mock import patch

        base = synthetic_runner([])

        def worse_on_audit(home, folder, procedure, seed, splits, deadline, audit=None, pool=None):
            result = base(home, folder, procedure, seed, splits, deadline, audit)
            if procedure != si.DEFAULT_PROCEDURE and "audit" in result["evaluations"]:
                result["evaluations"]["audit"] = dict(result["evaluations"]["audit"], nll=9.0)
                si.write(Path(folder) / "result.json", result)
            return result

        with patch.object(si, "train_and_evaluate", worse_on_audit):
            log = si.run_cycle(self.home, max_seconds=600)
        self.assertTrue(log["decision"]["sealed"]["passed"])
        self.assertFalse(log["decision"]["fresh_audit"]["passed"])
        self.assertFalse(log["decision"]["accepted"])
        self.assertEqual(si.champion(self.home)["version"], 0)

    def test_depth_is_proposed(self):
        diagnosis = {"findings": [{"weakness": "underfitting", "evidence": "x"}]}
        kinds = [p["kind"] for p in si.propose(diagnosis, si.DEFAULT_PROCEDURE, [], limit=8)]
        self.assertIn("depth_up", kinds)
        over = {"findings": [{"weakness": "overfitting", "evidence": "x"}]}
        kinds = [p["kind"] for p in si.propose(over, si.DEFAULT_PROCEDURE, [], limit=8)]
        self.assertIn("depth_down", kinds)


# ------------------------------------------------- decision 15: efficiency

V1 = copy.deepcopy(si.DEFAULT_PROCEDURE)
V1["training"]["lr"] = 0.0009
V2 = copy.deepcopy(V1)
V2["model"]["width"] = 128
COST = {"findings": [{"weakness": "compute_cost", "evidence": "x"}]}


def cost(train_flops, parameters=1000):
    return {"parameters": parameters, "train_flops": train_flops}


class EfficiencyBoundsTests(unittest.TestCase):
    def test_existing_procedure_ids_are_pinned(self):
        # UGINDATA/selfimprove v1/v2: absent steps keep the ids unchanged.
        self.assertEqual(si.procedure_id(V1), "3966a3870e9ff362")
        self.assertEqual(si.procedure_id(V2), "7aee6bd55d62f8b6")
        for p in (si.DEFAULT_PROCEDURE, V1, V2):
            si.validate_procedure(copy.deepcopy(p), steps=200)

    def test_new_bounds(self):
        for path, value in (("model.expansion", 0), ("model.expansion", 5),
                            ("training.batch", 0), ("training.batch", 9),
                            ("training.accumulate", 5), ("model.context", 128),
                            ("model.checkpoint_blocks", True), ("model.width", 36)):
            p = copy.deepcopy(V2)
            section, key = path.split(".")
            p[section][key] = value
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                si.validate_procedure(p, steps=200)
        p = copy.deepcopy(V2)
        for steps, ok in ((49, False), (50, True), (200, True), (201, False)):
            p["training"]["steps"] = steps
            with self.subTest(steps=steps):
                if ok:
                    si.validate_procedure(p, steps=200)
                else:
                    self.assertRaises(ValueError, si.validate_procedure, p, 200)
        with self.assertRaises(ValueError):  # fewer steps need the owner's budget
            si.validate_procedure(p)


class EfficiencyHypothesisTests(unittest.TestCase):
    def proposals(self, procedure=V2, history=(), limit=12, **kwargs):
        kwargs.setdefault("steps", 200)
        return {p["kind"]: p for p in si.propose(COST, procedure, list(history), limit=limit,
                                                 **kwargs)}

    def test_kinds_within_bounds_and_no_ancestor_from_v2(self):
        found = self.proposals(ancestors=[V1, si.DEFAULT_PROCEDURE])
        self.assertEqual(set(found), {"width_down", "width_down_lr", "expansion_down",
                                      "depth_down", "steps_down", "batch_down"})
        self.assertEqual(found["width_down"]["change"], {"model.width": 96})
        self.assertEqual(found["width_down_lr"]["change"],
                         {"model.width": 96, "training.lr": 0.0009 * 1.5})
        self.assertEqual(found["expansion_down"]["change"], {"model.expansion": 1})
        self.assertEqual(found["depth_down"]["change"], {"model.layers": 1})
        self.assertEqual(found["steps_down"]["change"],
                         {"training.steps": 150, "training.warmup": 37})
        self.assertEqual(found["batch_down"]["change"]["training.batch"], 2)
        self.assertAlmostEqual(found["batch_down"]["change"]["training.lr"],
                               0.0009 * 0.5 ** 0.5)
        known = {si.procedure_id(p) for p in (V1, si.DEFAULT_PROCEDURE)}
        for p in found.values():
            si.validate_procedure(p["procedure"], steps=200)
            self.assertNotIn(p["candidate_id"], known)
        # Without the step budget no fewer-step proposal.
        self.assertNotIn("steps_down", self.proposals(steps=None))

    def test_width_snaps_to_an_even_head_width_and_stops_at_the_bound(self):
        p = copy.deepcopy(V2)
        for width, expected in ((96, 72), (72, 48), (48, 32), (32, None)):
            p["model"]["width"] = width
            found = self.proposals(p).get("width_down")
            with self.subTest(width=width):
                if expected is None:
                    self.assertIsNone(found)
                else:
                    new = found["procedure"]["model"]
                    self.assertEqual(new["width"], expected)
                    self.assertEqual(new["width"] // new["heads"] % 2, 0)
        p = copy.deepcopy(V2)
        p["training"]["steps"] = 56  # 42 would be below a quarter of 200
        self.assertNotIn("steps_down", self.proposals(p))
        p["training"]["steps"] = 150
        self.assertEqual(self.proposals(p)["steps_down"]["procedure"]["training"]["steps"], 112)

    def test_larger_models_are_not_proposed_under_the_cost_rule(self):
        diagnosis = {"findings": [{"weakness": "underfitting", "evidence": "x"}]}
        kinds = [p["kind"] for p in si.propose(diagnosis, si.DEFAULT_PROCEDURE, [], limit=8,
                                               max_parameters=si._parameters(V1))]
        self.assertEqual(kinds, ["lr_up", "warmup_down"])

    def test_both_objectives_get_reserved_slots(self):
        diagnosis = {"findings": [
            {"weakness": "underfitting", "evidence": "x"},
            {"weakness": "unstable_updates", "evidence": "x"},
            {"weakness": "weak_domain", "domain": "Logik", "evidence": "x"},
            *COST["findings"]]}
        chosen = si.propose(diagnosis, V2, [], limit=6, steps=200)
        efficient = [p for p in chosen if p["kind"] in si.EFFICIENCY_KINDS]
        self.assertEqual((len(chosen), len(efficient)), (6, 3))
        # A group with fewer proposals leaves its slots to the other.
        only = si.propose({"findings": [*COST["findings"],
                                        {"weakness": "weak_domain", "domain": "Logik",
                                         "evidence": "x"}]}, V2, [], limit=6, steps=200)
        self.assertEqual([p["kind"] for p in only][0], "focus")
        self.assertEqual(len(only), 6)

    def record(self, kind, change, gain, saving, candidate="c"):
        return {"event": "experiment", "kind": kind, "change": change, "accepted": False,
                "parent_id": si.procedure_id(V2), "candidate_id": candidate,
                "relative_validation_gain": gain,
                "validation": {"relative_nll_gain": gain, "relative_cost_saving": saving}}

    def test_efficiency_prior_ranking_refuted_and_combinations(self):
        other = copy.deepcopy(V1)  # results of other parents steer the ranking
        history = [
            self.record("expansion_down", {"model.expansion": 1}, -0.005, 0.27),
            self.record("width_down", {"model.width": 48}, -0.05, 0.4),  # outside tolerance
        ]
        for r in history:
            r["parent_id"] = si.procedure_id(other)
        kinds = [p["kind"] for p in si.propose(COST, V2, history, limit=12, steps=200)]
        self.assertEqual(kinds[0], "expansion_down")
        self.assertEqual(kinds[-1], "width_down")  # tried, never within tolerance
        found = self.proposals(history=history)
        self.assertAlmostEqual(found["expansion_down"]["prior_mean_saving"], 0.27)
        self.assertIsNone(found["width_down"]["prior_mean_saving"])
        # Refuted on this parent: not again; two small savings are combined.
        steps = self.proposals()["steps_down"]
        depth = self.proposals()["depth_down"]
        history = [
            self.record("steps_down", steps["change"], -0.004, 0.08, steps["candidate_id"]),
            self.record("depth_down", depth["change"], -0.006, 0.06, depth["candidate_id"]),
        ]
        found = self.proposals(history=history)
        self.assertNotIn("steps_down", found)
        self.assertNotIn("depth_down", found)
        combined = found["combine_cost"]
        self.assertEqual(combined["change"], steps["change"] | depth["change"])
        self.assertIn("steps_down (+8.0%)", combined["rationale"])
        si.validate_procedure(combined["procedure"], steps=200)


class EfficiencyDecisionTests(unittest.TestCase):
    reference = summary(2.0, [2.0, 2.1, 1.9], {"A": 2.0, "B": 2.0}, exact=5)

    def candidate(self, factor, seeds=(1, 1, 1), domains=(1, 1), exact=5):
        return summary(2.0 * factor, [x * factor * s for x, s in zip([2.0, 2.1, 1.9], seeds)],
                       {"A": 2.0 * factor * domains[0], "B": 2.0 * factor * domains[1]},
                       exact=exact)

    def test_without_costs_the_rule_is_unchanged(self):
        candidate = self.candidate(0.9)
        plain = si.compare(self.reference, candidate)
        self.assertTrue(plain["passed"])
        self.assertNotIn("objective", plain)
        self.assertEqual(plain, si.compare(self.reference, candidate, None, None, 2.0, "quality"))
        # A cost missing on one side, or for the efficiency path, passes nothing.
        for args in ((None, None, None, "efficiency"), (cost(100), None), (None, cost(100))):
            with self.subTest(args=args):
                self.assertFalse(si.compare(self.reference, candidate, *args)["passed"])

    def test_efficiency_path_passes_and_fails(self):
        ok = si.compare(self.reference, self.candidate(1.005), cost(100), cost(85))
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["objective"], "efficiency")
        self.assertAlmostEqual(ok["relative_cost_saving"], 0.15)
        self.assertFalse(ok["every_seed_better"])  # tolerance instead
        cases = {
            "saving too small": (self.candidate(1.0), cost(95)),
            "nll 2% worse": (self.candidate(1.02), cost(50)),
            "one seed 1.5% worse": (self.candidate(1.0, seeds=(1.015, 0.995, 0.99)), cost(50)),
            "domain 6% worse": (self.candidate(1.0, domains=(1.06, 0.95)), cost(50)),
            "exact lower": (self.candidate(1.0, exact=4), cost(50)),
            "more parameters": (self.candidate(1.0), cost(50, parameters=1001)),
            "cost unknown": (self.candidate(1.0), None),
        }
        for name, (candidate, spent) in cases.items():
            with self.subTest(name):
                self.assertFalse(si.compare(self.reference, candidate, cost(100), spent)["passed"])

    def test_quality_anchor_stops_compounding_losses(self):
        candidate = self.candidate(1.0075)  # 0.75 % worse than this reference
        self.assertTrue(si.compare(self.reference, candidate, cost(100), cost(80))["passed"])
        # The reference itself is already 0.9 % above the last quality level.
        anchored = si.compare(self.reference, candidate, cost(100), cost(80), anchor=2.0 / 1.009)
        self.assertFalse(anchored["passed"])
        self.assertGreater(anchored["anchor_drift"], si.EFFICIENCY_NLL_TOLERANCE)

    def test_quality_path_never_costs_more(self):
        better = self.candidate(0.9)
        self.assertFalse(si.compare(self.reference, better, cost(100), cost(101))["passed"])
        same = si.compare(self.reference, better, cost(100), cost(100))
        self.assertEqual((same["passed"], same["objective"], same["dominating"]),
                         (True, "quality", False))
        cheaper = si.compare(self.reference, better, cost(100), cost(70))
        self.assertTrue(cheaper["dominating"])
        self.assertEqual(cheaper["objective"], "quality")
        # A later stage keeps the path chosen at selection.
        self.assertFalse(si.compare(self.reference, better, cost(100), cost(100),
                                    objective="efficiency")["passed"])

    def test_selection_order(self):
        def experiment(cid, objective, gain=0.0, saving=0.0, dominating=False):
            return ({"candidate_id": cid}, None, None, {"validation": {
                "objective": objective, "relative_nll_gain": gain,
                "relative_cost_saving": saving, "dominating": dominating}})

        found = [experiment("e2", "efficiency", saving=0.3),
                 experiment("e1", "efficiency", saving=0.5),
                 experiment("q1", "quality", gain=0.05),
                 experiment("q2", "quality", gain=0.08),
                 experiment("d1", "quality", gain=0.03, dominating=True),
                 experiment("e0", "efficiency", saving=0.5)]
        ranked = [e[0]["candidate_id"] for e in sorted(found, key=si._rank)]
        self.assertEqual(ranked, ["d1", "q2", "q1", "e0", "e1", "e2"])


def synthetic_cost(procedure, steps=10):
    """Synthetic but consistent cost (not a measurement)."""
    t = procedure["training"]
    parameters = si._parameters(procedure)
    tokens = 100 * t.get("steps", steps) * t["batch"] * t["accumulate"]
    return {"parameters": parameters, "inference_flops_per_token": 2 * parameters,
            "steps": t.get("steps", steps), "train_tokens": tokens,
            "train_target_tokens": tokens // 2, "train_flops": 6 * parameters * tokens}


def cost_runner(calls, nll_of):
    """Fake train_and_evaluate with synthetic costs and NLLs (not a performance claim)."""

    def fake(home, folder, procedure, seed, splits, deadline, audit=None, pool=None):
        folder = Path(folder)
        cached = folder / "result.json"
        if cached.exists() and all(x in si.read(cached)["evaluations"] for x in splits):
            return si.read(cached)
        if not cached.exists():
            calls.append(str(folder))
        nll = nll_of(procedure, folder)
        evaluation = {
            "nll": nll + seed * 1e-4, "exact": 5, "examples": 10,
            "domains": {d: {"nll": nll, "exact": 1, "examples": 5} for d in ("A", "B")},
        }
        (folder / "run").mkdir(parents=True, exist_ok=True)
        checkpoint = folder / "run" / "step-000000010.pt"
        checkpoint.write_bytes(f"{folder}".encode())
        result = {
            "seed": seed, "procedure_id": si.procedure_id(procedure),
            "curve": [4.0 - i * 0.01 for i in range(200)], "clipped_fraction": 0.0,
            "checkpoint": str(checkpoint.relative_to(Path(home))),
            "checkpoint_sha256": si.digest(checkpoint), "cost": synthetic_cost(procedure),
            "evaluations": {split: evaluation for split in splits},
        }
        si.write(cached, result)
        return result

    return fake


def drifting(procedure, folder, confirm=0.02):
    """NLL grows with the compute saved: 2 % of the saving (synthetic)."""
    saving = 1 - (synthetic_cost(procedure)["train_flops"]
                  / synthetic_cost(si.DEFAULT_PROCEDURE)["train_flops"])
    return 2.0 * (1 + (confirm if "confirm" in Path(folder).parts else 0.02) * saving)


class EfficiencyCycleTests(unittest.TestCase):
    """Cycles with synthetic costs and measurements (not a performance claim)."""

    def setUp(self):
        from unittest.mock import patch

        self.patch = patch
        self.temp = tempfile.TemporaryDirectory()
        self.home = Path(self.temp.name) / "si"
        si.initialize(self.home, level=1, steps=10, seeds=(1, 2), confirm_seeds=(3, 4))
        self.calls = []

    def tearDown(self):
        self.temp.cleanup()

    def cycle(self, nll_of=drifting):
        with self.patch.object(si, "train_and_evaluate", cost_runner(self.calls, nll_of)):
            return si.run_cycle(self.home, max_seconds=600)

    def test_efficiency_acceptance_with_confirmation_tolerance_and_anchor(self):
        log = self.cycle()
        decision = log["decision"]
        self.assertTrue(decision["accepted"], decision)
        self.assertEqual(decision["objective"], "efficiency")
        # Fresh seeds: worse on every seed, accepted within the tolerance.
        self.assertFalse(decision["confirmation"]["every_seed_better"])
        self.assertTrue(decision["confirmation"]["passed"])
        self.assertGreaterEqual(decision["sealed"]["relative_cost_saving"], 0.1)
        version = si.read(self.home / "versions" / f"v{decision['version']:04d}.json")
        self.assertEqual(version["objective"], "efficiency")
        self.assertLess(version["cost"]["train_flops"], log["reference_cost"]["train_flops"])
        # The anchor of a champion from before decision 15: its own measurement.
        self.assertEqual(version["quality_anchor"], log["quality_anchor"])
        self.assertEqual(version["quality_anchor"]["version"], 0)
        self.assertAlmostEqual(version["quality_anchor"]["validation"], 2.00015)
        records = [r for r in si.knowledge(self.home) if r["event"] == "experiment"]
        chosen = [r for r in records if r["accepted"]]
        self.assertEqual(chosen[0]["objective"], "efficiency")
        self.assertGreaterEqual(chosen[0]["relative_cost_saving"], 0.1)
        self.assertIn("cost", chosen[0])
        self.assertEqual(chosen[0]["quality_anchor"], log["quality_anchor"])
        self.assertEqual(decision["quality_anchor"], log["quality_anchor"])
        self.assertEqual(decision["cost"], version["cost"])
        status = si.status(self.home)
        self.assertEqual(status["objective"], "efficiency")
        self.assertEqual(status["last_decision"]["objective"], "efficiency")
        # Next cycle: further steps stay within 1 % of the new reference but
        # not of the anchor, so the losses cannot add up.
        log = self.cycle()
        self.assertFalse(log["decision"]["accepted"])
        self.assertEqual(log["quality_anchor"], version["quality_anchor"])
        drifts = [r["validation"]["anchor_drift"] for r in log["experiments"]
                  if r["kind"] in si.EFFICIENCY_KINDS and "validation" in r]
        self.assertTrue(drifts)
        self.assertTrue(all(d > si.EFFICIENCY_NLL_TOLERANCE for d in drifts))

    def test_confirmation_outside_the_tolerance_rolls_back(self):
        log = self.cycle(lambda p, f: drifting(p, f, confirm=0.1))
        self.assertTrue(log["decision"]["sealed"]["passed"])
        self.assertFalse(log["decision"]["confirmation"]["passed"])
        self.assertIn("rolled_back", log["decision"])
        self.assertEqual(si.champion(self.home)["version"], 0)

    def test_exhausted_champion_skips_without_retraining(self):
        def worse(procedure, folder):
            return 2.0 if procedure == si.DEFAULT_PROCEDURE else 2.1

        for _ in range(5):
            log = self.cycle(worse)
            if "exhausted" in log:
                break
        self.assertIn("exhausted", log)
        cycles = sorted(p.name for p in (self.home / "cycles").iterdir())
        before = list(self.calls)
        again = self.cycle(worse)
        self.assertIn("exhausted", again)
        self.assertEqual(self.calls, before)  # no reference retraining
        self.assertEqual(sorted(p.name for p in (self.home / "cycles").iterdir()), cycles)
        self.assertTrue(si.status(self.home)["exhausted"])
        tried = {r["candidate_id"] for r in si.knowledge(self.home)}
        self.assertEqual(len(tried), 9)  # every untried hypothesis got its turn
        # New knowledge (or a new champion) makes it worth a cycle again.
        si._learn(self.home, {"event": "note"})
        self.assertFalse(si.status(self.home)["exhausted"])

    def test_pruning_keeps_evidence_and_verify_passes(self):
        log = self.cycle()
        version = log["decision"]["version"]
        cycle = self.home / "cycles" / "c0001"
        checkpoints = {p.relative_to(self.home) for p in cycle.rglob("*.pt")}
        sealed = {Path(n) for n in si.read(self.home / "versions" /
                                           f"v{version:04d}.evidence.json")}
        self.assertTrue(checkpoints)
        self.assertEqual(checkpoints, {p for p in sealed if p.suffix == ".pt"})
        self.assertTrue(si.verify(self.home)["verified"])
        # Leftovers of interrupted runs go; an unfinished cycle stays as it is.
        stale = cycle / "candidates" / "x" / "seed-1" / "interrupted-1"
        stale.mkdir(parents=True)
        (stale / "step-000000005.pt").write_bytes(b"12345")
        open_cycle = self.home / "cycles" / "c0009" / "reference" / "seed-1"
        open_cycle.mkdir(parents=True)
        (open_cycle.parent.parent / "cycle.json").write_text("{}")
        (open_cycle / "step-000000005.pt").write_bytes(b"x")
        self.assertEqual(si.prune(self.home), 5)
        self.assertFalse(stale.exists())
        self.assertTrue((open_cycle / "step-000000005.pt").exists())
        # Without a seal (versions before 0.21) everything the acceptance
        # relied on stays: reference, selected candidate, confirmation runs.
        (self.home / "versions" / f"v{version:04d}.evidence.json").unlink()
        si.prune(self.home)
        self.assertEqual({p.relative_to(self.home) for p in cycle.rglob("*.pt")}, checkpoints)
        self.assertIn(("candidates", log["decision"]["selected"]),
                      {p.relative_to(cycle).parts[:2] for p in cycle.rglob("*.pt")})
        result = si.verify(self.home)
        self.assertTrue(result["verified"])
        self.assertEqual(result["scope"], "legacy: selected checkpoints only")


class MeasurementTests(unittest.TestCase):
    """train_and_evaluate with a fake child (no torch needed)."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.home = Path(self.temp.name) / "si"
        si.initialize(self.home, level=1, steps=10, seeds=(1, 2), confirm_seeds=(3, 4))
        self.calls = []

    def tearDown(self):
        self.temp.cleanup()

    def bounded(self, home, operation, args, log, seconds, writable):
        args = [str(a) for a in args]
        self.calls.append(operation)
        if operation == "train":
            run = Path(args[args.index("--output") + 1])
            run.mkdir()
            (run / "metrics.jsonl").write_text("".join(json.dumps(
                {"step": n, "train_nll": 1.0, "gradient_norm": 0.5, "tokens": 40,
                 "target_tokens": 20}) + "\n" for n in range(1, 11)))
            (run / "step-000000010.pt").write_text("weights")
        else:
            Path(args[args.index("--output") + 1]).write_text(json.dumps(
                {"nll": 1.0, "exact": 1, "examples": 2, "domains": {}}))

    def attempt(self, folder, splits, tokens=400, replay=None):
        import time
        from unittest.mock import patch

        def counted(home, procedure, seed, deadline):
            return {"parameters": 1, "train_tokens": tokens, "train_flops": 1}

        with patch.object(si, "_bounded", self.bounded), \
                patch.object(si, "run_cost", replay or counted):
            return si.train_and_evaluate(self.home, self.home / folder, si.DEFAULT_PROCEDURE, 1,
                                         splits, time.monotonic() + 60)

    def test_train_seconds_survive_later_evaluations(self):
        first = self.attempt("a", ("validation",))
        self.assertGreater(first["train_seconds"], 0)
        self.assertEqual(first["cost"]["train_tokens"], 400)
        second = self.attempt("a", ("validation", "sealed"))
        self.assertEqual(second["train_seconds"], first["train_seconds"])
        self.assertEqual(self.calls, ["train", "evaluate", "evaluate"])

    def test_a_missing_cost_is_measured_later(self):
        def broken(home, procedure, seed, deadline):
            raise RuntimeError("replay child failed")

        first = self.attempt("c", ("validation",), replay=broken)
        self.assertNotIn("cost", first)
        self.assertIn("replay child failed", first["cost_error"])
        self.assertNotIn("failed", first)
        again = self.attempt("c", ("validation",))  # cached run, cost now measured
        self.assertEqual(again["cost"]["train_tokens"], 400)
        self.assertNotIn("cost_error", si.read(self.home / "c" / "result.json"))
        self.assertEqual(self.calls, ["train", "evaluate"])

    def test_logged_tokens_must_match_the_replay(self):
        result = self.attempt("b", ("validation",), tokens=399)
        self.assertIn("Logged training tokens differ", result["failed"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional training dependency")
class ShortRealCycleTests(unittest.TestCase):
    def test_short_cycle_mechanics(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "si"
            si.initialize(home, level=1, steps=12, seeds=(1, 2), confirm_seeds=(3, 4))
            log = si.run_cycle(home, max_seconds=900)
            self.assertIn("diagnosis", log)
            self.assertTrue(log["hypotheses"])
            self.assertEqual(len(log["experiments"]), len(log["hypotheses"]))
            records = [r for r in si.knowledge(home) if r["event"] == "experiment"]
            self.assertEqual(len(records), len(log["hypotheses"]))
            current = si.champion(home)
            self.assertIn(current["status"], ("accepted",))
            if log["decision"]["accepted"]:
                self.assertEqual(current["version"], log["decision"]["version"])
                self.assertTrue(log["decision"]["confirmation"]["passed"])
            else:
                self.assertEqual(current["version"], 0)
            # Restart view: a fresh status read reproduces the stored champion.
            self.assertEqual(si.status(home)["champion"], current["version"])
            self.assertEqual(json.loads((home / "champion.json").read_text())["version"],
                             current["version"])

    def test_cost_is_replayed_here_and_matches_the_logged_tokens(self):
        import time

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "si"
            si.initialize(home, level=1, steps=12, seeds=(1, 2), confirm_seeds=(3, 4))
            procedure = copy.deepcopy(si.DEFAULT_PROCEDURE)
            procedure["training"]["steps"] = 9  # fewer steps than the budget
            si.validate_procedure(procedure, steps=12)
            result = si.train_and_evaluate(home, home / "a", procedure, 1, ("validation",),
                                           time.monotonic() + 900)
            self.assertNotIn("failed", result)
            metrics = [json.loads(line) for line in
                       (home / "a" / "run" / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(len(metrics), 9)
            spent = result["cost"]
            self.assertEqual(spent["steps"], 9)
            self.assertEqual(spent["train_tokens"], sum(m["tokens"] for m in metrics))
            self.assertEqual(spent["train_target_tokens"],
                             sum(m["target_tokens"] for m in metrics))
            # One replay per sampler: a wider model reuses it and costs more.
            wider = copy.deepcopy(procedure)
            wider["model"]["width"] = 96
            other = si.run_cost(home, wider, 1, time.monotonic() + 60)
            self.assertEqual(other["train_tokens"], spent["train_tokens"])
            self.assertGreater(other["train_flops"], spent["train_flops"])
            self.assertEqual(len(list((home / "costs").glob("*.json"))), 1)

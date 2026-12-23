"""Persistent owner-started curriculum, bounded strategy learning and memory."""

import argparse
import contextlib
import functools
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .common import atomic_write, canonical
from .metastudy import MAX_PILOT_STEPS
from .modeldata import review_gate, review_score
from .resourceguard import (
    SOFT_MEMORY_FRACTION,
    CPUQuota,
    ResourceDeferred,
    ScopeMemory,
    ThermalGuard,
    hardware,
    launching,
    memory_exit,
    process_tree_usage,
    process_usage,
)
from .trainservice import best as best_checkpoint
from .trainservice import command as train_command
from .trainservice import digest, initialize_directory, latest
from .trainservice import initialize as init_training
from .trainservice import run as run_training

RATES = (0.0001, 0.0003, 0.001)
# Plan schema 2 (owner-ordered repair, 2026-11): real rounds instead of the
# warmup-only 100-step rounds of schema 1. Each round has its own seed, a
# warmup of a tenth of the round (at most 100 updates), cosine decay to 10 %,
# passes over the whole train split and exact validation at every checkpoint.
ROUND_STEPS, ROUND_BATCH, EVAL_EVERY, EVAL_LIMIT = 1500, {"cuda": 16, "cpu": 8}, 100, 48
# Learning-rate pilots of the controlled mode: warmup 0 and enough updates
# that the validation NLL gains differ by more than seed noise.
PILOT_STEPS = 50
# Owner 23.11.2026 (1): this pair; on an unchanged start the pilots run only
# every PILOT_EVERY-th round, the rounds between reuse their choice.
PILOT_RATES, PILOT_EVERY = (0.0001, 0.0003), 5
PILOTS_RAN = ("controlled_validation", "owner_default_no_eligible_gain")
PILOTS_SKIPPED = "pilots_skipped_unchanged_start"


def procedure(plan, folder):
    """Trainer procedure of one round (None: schema 1, trainer defaults)."""
    if plan.get("schema", 1) < 2:
        return None
    seed = int(hashlib.sha256(Path(folder).name.encode()).hexdigest()[:8], 16) % 2**31
    return {
        "warmup": min(100, plan["steps"] // 10),
        "seed": seed,
        "schedule": "cosine",
        "sampler": "epoch",
        "eval_limit": EVAL_LIMIT,
        "eval_exact": True,
        "train_eval": True,
    }


def round_training(plan, folder):
    """init_training keywords shared by every round of a plan."""
    v2 = plan.get("schema", 1) >= 2
    return {
        "steps": plan["steps"],
        "batch": plan.get("batch", 2),
        "device": plan["device"],
        "eval_every": min(EVAL_EVERY if v2 else 20, plan["steps"]),
        "procedure": procedure(plan, folder),
    }


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    atomic_write(path, canonical(value))


def save_plan(home, plan):
    payload = canonical(plan)
    fingerprint = hashlib.sha256(payload).hexdigest()
    snapshots = home / "plans"
    snapshots.mkdir(exist_ok=True)
    path = snapshots / (fingerprint + ".json")
    if path.exists() and path.read_bytes() != payload:
        raise ValueError("Existing learning-plan snapshot changed")
    if not path.exists():
        atomic_write(path, payload)
    # This is the single authoritative commit. Human-readable compatibility
    # mirrors may be repaired after a crash without changing the active plan.
    write(home / "plan-current.json", {"sha256": fingerprint})
    atomic_write(home / "plan.json", payload)
    atomic_write(home / "plan.sha256", (fingerprint + "\n").encode())


def initialize(
    home,
    rounds=8,
    steps=ROUND_STEPS,
    max_level=8,
    device="cpu",
    config=None,
    strategy_mode="controlled",
    meta_steps=PILOT_STEPS,
    explore=False,
    research_reference=None,
    initializer=None,
    workflow=None,
    batch=None,
    subject=None,
):
    if sys.platform != "linux":
        raise RuntimeError(
            "The integrated learning supervisor currently requires Linux"
        )
    batch = ROUND_BATCH.get(device, 8) if batch is None else batch
    for value, high in ((rounds, 32), (steps, 100000), (max_level + 1, 9), (batch, 64)):
        if type(value) is not int or not 1 <= value <= high:
            raise ValueError("Invalid owner learning budget")
    if device not in ("cpu", "cuda"):
        raise ValueError("Explicit device required")
    if type(explore) is not bool or research_reference and not explore:
        raise ValueError("A research reference requires the exploration mode")
    if (
        strategy_mode not in ("controlled", "adaptive")
        or type(meta_steps) is not int
        or not 1 <= meta_steps <= MAX_PILOT_STEPS
    ):
        raise ValueError("Invalid bounded strategy-comparison budget")
    home = Path(home).resolve()
    home.mkdir(parents=True, exist_ok=False)
    if config:
        shutil.copyfile(config, home / "config.json")
    else:
        write(
            home / "config.json",
            {
                "width": 64,
                "layers": 2,
                "heads": 4,
                "context": 256,
                "expansion": 3,
                "checkpoint_blocks": False,
            },
        )
    from .modeltypes import configuration

    cfg = configuration(read(home / "config.json"))
    cfg.validate()
    if cfg.context < 192:
        raise ValueError(
            "The built-in curriculum requires at least 192 bytes of context"
        )
    initial_sha = None
    if initializer:
        from .modelbundle import inspect_bundle

        metadata, _ = inspect_bundle(initializer, cfg.parameters())
        if configuration(metadata["config"]) != cfg:
            raise ValueError("Initial learner bundle/configuration mismatch")
        shutil.copyfile(initializer, home / "initial.npz")
        initial_sha = digest(home / "initial.npz")
    reference_sha = None
    if research_reference:
        from .researchlab import private_location, read_json, validate_suite

        suite, _ = read_json(private_location(research_reference), 60000)
        validate_suite(suite)
        write(home / "research-reference.json", suite)
        reference_sha = digest(home / "research-reference.json")
    workflow_sha = None
    if workflow:
        from .learningflows import setup

        workflow_sha = setup(
            home, workflow, home / "research-reference.json" if reference_sha else None
        )
    plan = {
        "schema": 2,
        "rounds": rounds,
        "steps": steps,
        "batch": batch,
        "max_level": max_level,
        "device": device,
        "config_sha256": digest(home / "config.json"),
        "strategy_mode": strategy_mode,
        "meta_steps": meta_steps,
        "explore": explore,
        "research_reference_sha256": reference_sha,
        "initialize_sha256": initial_sha,
        "workflow_sha256": workflow_sha,
    }
    if subject:  # a per-subject expert (decision 17) sees only its subject
        plan["subject"] = subject
    save_plan(home, plan)
    write(
        home / "state.json",
        {"phase": "ready", "level": 0, "rounds": [], "current": None},
    )
    write(home / "request.json", {"desired": "stop"})
    (home / "rounds").mkdir()
    return plan


@functools.lru_cache(maxsize=16)
def _start_digest(path, size, modified):
    """A grown start bundle has 62 MB and the status views call plan_at every
    few seconds: hashed once per process and file state."""
    return digest(path)


def _pinned(path, sha):
    info = path.stat()
    return _start_digest(path, info.st_size, info.st_mtime_ns) == sha


def plan_at(home):
    if (home / "plan-current.json").is_file():
        fingerprint = read(home / "plan-current.json")["sha256"]
        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 64
            or any(c not in "0123456789abcdef" for c in fingerprint)
        ):
            raise ValueError("Invalid learning-plan pointer")
        path = home / "plans" / (fingerprint + ".json")
        if path.is_symlink() or digest(path) != fingerprint:
            raise ValueError("Learning plan snapshot changed")
        plan = read(path)
    else:
        plan = read(home / "plan.json")
        if digest(home / "plan.json") != (home / "plan.sha256").read_text().strip():
            raise ValueError("Learning plan changed")
    if digest(home / "config.json") != plan["config_sha256"]:
        # After growth config.json mirrors the plan's pinned configuration: a
        # crash between the two writes is repaired from the snapshot.
        snapshot = home / "configs" / (plan["config_sha256"] + ".json")
        payload = (
            snapshot.read_bytes() if snapshot.is_file() and not snapshot.is_symlink() else b""
        )
        if hashlib.sha256(payload).hexdigest() != plan["config_sha256"]:
            raise ValueError("Learning plan changed")
        atomic_write(home / "config.json", payload)
    if (
        plan.get("research_reference_sha256")
        and digest(home / "research-reference.json")
        != plan["research_reference_sha256"]
    ):
        raise ValueError("Research reference changed")
    if plan.get("initialize_sha256") and not _pinned(
        home / "initial.npz", plan["initialize_sha256"]
    ):
        raise ValueError("Initial learner bundle changed")
    start = plan.get("start")
    if start and not (
        (home / start["bundle"]).resolve().is_relative_to(home / "starts")
        and _pinned(home / start["bundle"], start["sha256"])
    ):
        raise ValueError("Start bundle of the upgraded plan changed")
    if plan.get("workflow_sha256"):
        from .learningflows import profile_at

        profile_at(home, plan)
    return plan


def previous_bundle(home, state, plan):
    """The model the next round starts from: the newest accepted bundle of
    this plan's rounds; an upgraded plan starts from its chosen start (None:
    fresh weights), never from the rounds before the upgrade."""
    history = plan.get("history_rounds", 0)
    for record in reversed(state["rounds"][history:]):
        if record.get("accepted", True):
            return home / record["bundle"]
    if "history_rounds" in plan:
        return home / plan["start"]["bundle"] if plan.get("start") else None
    return home / "initial.npz" if plan.get("initialize_sha256") else None


def start_sha256(state, plan):
    """sha256 of previous_bundle without hashing it (every start is pinned:
    a record's bundle_sha256, the plan's start, or initial.npz)."""
    history = plan.get("history_rounds", 0)
    for record in reversed(state["rounds"][history:]):
        if record.get("accepted", True):
            return record["bundle_sha256"]
    if "history_rounds" in plan:
        return plan["start"]["sha256"] if plan.get("start") else None
    return plan.get("initialize_sha256")


def round_inputs(home, record):
    """(start, data) sha256 a recorded round trained from; (None, None) if unreadable."""
    try:
        t = read((home / record["bundle"]).parent.parent / "training" / "plan.json")
        return t["initialize_sha256"], t["data_sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        return None, None


def same_start(home, state, plan):
    """(index, record) of the rounds that trained from the current start, newest
    first. This is a contiguous tail: a start changes only through an accepted
    round, upgrade, grow or follow_core (an expert's rejected rebuild round
    trained from another start and ends it early)."""
    start = start_sha256(state, plan)
    for index in range(len(state["rounds"]) - 1, plan.get("history_rounds", 0) - 1, -1):
        record = state["rounds"][index]
        if start is None or round_inputs(home, record)[0] != start:
            return
        yield index, record


def pilot_rates(home, record):
    """The learning rates a recorded round's pilots compared; None if unreadable."""
    try:
        folder = (home / record["bundle"]).parent.parent
        return tuple(read(folder / "strategies" / "plan.json")["rates"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def pilot_reuse(home, state, plan):
    """{"lr", "round"} of the newest pilot run on the current start if fewer than
    PILOT_EVERY-1 rounds skipped theirs since; None = pilots run."""
    skipped = 0
    for index, record in same_start(home, state, plan):
        sel = record.get("strategy_selection")
        if sel in PILOTS_RAN:
            # Only a choice between the owner's pair of 23.11.2026 is reused.
            due = (skipped >= PILOT_EVERY - 1 or record["lr"] not in PILOT_RATES
                   or pilot_rates(home, record) != PILOT_RATES)
            return None if due else {"lr": record["lr"], "round": index}
        if sel != PILOTS_SKIPPED:
            return None  # adaptive or other selections: pilots run
        skipped += 1
    return None


def extend(home, rounds):
    import fcntl

    if type(rounds) is not int or not 1 <= rounds <= 32:
        raise ValueError("Each explicit extension must authorize 1..32 rounds")
    home = Path(home).resolve()
    with (home / "learning.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError(
                "Stop the learning supervisor before extending its budget"
            ) from None
        plan = plan_at(home)
        state = read(home / "state.json")
        save_plan(home, plan)
        plan["rounds"] += rounds
        save_plan(home, plan)
        if state["phase"] == "budget_complete":
            state["phase"] = "ready"
        write(home / "state.json", state)
        return {
            "authorized_rounds": plan["rounds"],
            "completed_rounds": len(state["rounds"]),
            "training_started": False,
        }


def experts(home):
    """Owner command (decision 17): from now on every recorded round is
    followed by one round of a per-subject expert (see ``expert_round``).
    The supervisor must be stopped."""
    import fcntl

    home = Path(home).resolve()
    with (home / "learning.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("Stop the learning supervisor first") from None
        plan = plan_at(home)
        if plan.get("subject") or plan.get("schema", 1) < 2:
            raise ValueError("Experts belong to a core plan with real rounds (schema 2)")
        save_plan(home, dict(plan, experts=True))
        return {"experts": True, "subjects": list(GATE_DOMAINS), "training_started": False}


# Start candidates of an upgrade, trained alike for one new-style round.
STARTS = ("live", "best", "fresh")
UPGRADE_LR = 0.001


def upgrade(home, start="auto", steps=ROUND_STEPS, batch=None, max_seconds=86400):
    """Owner command: move a schema-1 plan to schema 2 (real rounds).

    Every plan snapshot and the whole round history stay; the round pending
    under the old plan is set aside (kept on disk). The new plan continues
    from ``start``: "live" (the last bundle), "best" (the bundle with the
    lowest review NLL so far), "fresh" (new random weights) or "auto": all
    three train one new-style round on the new data in upgrades/<id>/, a
    copy that never touches the round chain, and the trained candidate with
    the most solved answerable review items (lower NLL breaks ties) becomes
    the start. The supervisor must be stopped.
    """
    import fcntl

    if start not in ("auto", *STARTS):
        raise ValueError("Unknown upgrade start")
    home = Path(home).resolve()
    with (home / "learning.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("Stop the learning supervisor before the upgrade") from None
        plan = plan_at(home)
        if plan.get("schema", 1) >= 2:
            raise ValueError("The learning plan already uses real rounds (schema 2)")
        state = read(home / "state.json")
        new = dict(plan, schema=2, steps=steps, history_rounds=len(state["rounds"]))
        new["meta_steps"] = max(plan["meta_steps"], PILOT_STEPS)
        new["batch"] = ROUND_BATCH.get(plan["device"], 8) if batch is None else batch
        pointer = home / "plan-current.json"
        new["upgraded_from_sha256"] = (
            read(pointer)["sha256"] if pointer.is_file() else digest(home / "plan.json")
        )
        for value, high in ((steps, 100000), (new["batch"], 64)):
            if type(value) is not int or not 1 <= value <= high:
                raise ValueError("Invalid owner learning budget")
        live = previous_bundle(home, state, plan)
        candidates = ({"live": live} if live else {}) | {"fresh": None}
        nll = {
            i: read(home / r["report"])["candidate"]["nll"]
            for i, r in enumerate(state["rounds"])
        }
        if nll:
            lowest = home / state["rounds"][min(nll, key=nll.get)]["bundle"]
            if lowest != live:
                candidates["best"] = lowest
        if start != "auto" and start not in candidates:
            raise ValueError("No such start bundle in this learning home")
        names = list(candidates) if start == "auto" else [start]
        measured, chosen = {}, candidates[names[0]]
        if start == "auto":
            folder = home / "upgrades" / uuid.uuid4().hex
            folder.mkdir(parents=True)
            write(folder / "request.json", {"desired": "run"})
            rows = round_data(home, state, new, folder)[0]
            deadline = time.monotonic() + max_seconds
            for name in names:
                measured[name] = _upgrade_trial(
                    home, new, folder, name, candidates[name], rows, deadline
                )
            winner = max(names, key=lambda n: (measured[n]["score"], -measured[n]["nll"]))
            chosen = folder / winner / "model.npz"
            measured = {"folder": str(folder.relative_to(home)), "winner": winner,
                        "trained_start": True, "candidates": measured}
            write(folder / "report.json", measured)
        if chosen:
            sha = digest(chosen)
            (home / "starts").mkdir(exist_ok=True)
            target = home / "starts" / (sha + ".npz")
            if not target.exists():
                shutil.copyfile(chosen, target)
            new["start"] = {"bundle": str(target.relative_to(home)), "sha256": sha,
                            "choice": measured.get("winner", start)}
        else:
            new["start"] = None
        if state.get("current"):
            state.setdefault("set_aside", []).append(state["current"])
        state.update(current=None, phase="ready")
        state.pop("active_training", None)
        state.pop("error", None)
        state.setdefault("upgrades", []).append(
            {"from_plan_sha256": new["upgraded_from_sha256"], "at": time.time(),
             "history_rounds": new["history_rounds"], "start": new["start"],
             "measurement": measured or None}
        )
        save_plan(home, new)
        write(home / "state.json", state)
        return {"plan": new, "measurement": measured or None,
                "set_aside": state.get("set_aside", []), "training_started": False}


def _upgrade_trial(home, plan, folder, name, initializer, rows, deadline):
    """One start candidate: a full new-style round on a copy, then the review."""
    work = folder / name
    work.mkdir()
    initialize_directory(
        init_training,
        work / "training",
        home / "config.json",
        folder / "data.sqlite",
        initializer=initializer,
        lr=UPGRADE_LR,
        **round_training(plan, folder),  # same seed for every candidate
    )
    train_command(work / "training", "run")
    result = run_training(work / "training", max_seconds=max(1, int(deadline - time.monotonic())))
    if result["state"] != "completed":
        raise InterruptedError(f"Upgrade measurement {name} {result['state']}; run it again")
    checkpoint, record = best_checkpoint(work / "training")
    checkpoint = checkpoint or latest(work / "training")[1]
    report_path = work / "report.json"
    for operation, args in (
        ("lesson-review", ["--checkpoint", checkpoint, "--data", folder / "data.sqlite",
                           "--output", report_path, "--limit", review_limit(rows),
                           "--device", plan["device"]]),
        ("export", ["--checkpoint", checkpoint, "--output", work / "model.npz"]),
    ):
        bounded_task(operation, args, work / (operation + ".log"), control_home=folder,
                     seconds=max(1, int(deadline - time.monotonic())))
    report = read(report_path)
    return {
        "initializer": str(initializer.relative_to(home)) if initializer else None,
        "score": review_score(report),
        "nll": report["candidate"]["nll"],
        "exact": report["candidate"]["exact"],
        "examples": report["candidate"]["examples"],
        "selected_step": record["step"] if record else None,
        "gate": review_gate(report, GATE_DOMAINS, GATE_MIN_EXAMPLES),
        "report_sha256": digest(report_path),
        "bundle_sha256": digest(work / "model.npz"),
    }


# Decision 17: the owner's growth ends where a GTX 950M (4 GB) still trains.
GROWTH_LIMIT = {"layers": 8, "width": 384}


def grow(home, layers, width, max_seconds=3600):
    """Owner command (decision 17): continue with a bigger model that starts
    with the same answers: the last accepted bundle with more layers and, at
    the same head width, more width (function-preserving, see modelcore).

    A new plan version like ``upgrade``: every snapshot and the whole round
    history stay, the pending round is set aside, the grown bundle is the
    start. The supervisor must be stopped.
    """
    import fcntl

    from .modelbundle import inspect_bundle

    home = Path(home).resolve()
    with (home / "learning.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("Stop the learning supervisor before growing") from None
        plan = plan_at(home)
        if any((home / "experts").glob("*/plan.sha256")):
            # They have the old architecture and could never follow the core.
            raise ValueError("Remove the experts folder before growing; they start again")
        state = read(home / "state.json")
        old = read(home / "config.json")
        live = previous_bundle(home, state, plan)
        if plan.get("schema", 1) < 2 or "kind" in old or not live:
            raise ValueError("Growth needs real rounds (schema 2) and a learned transformer")
        for record in state["rounds"]:
            if home / record["bundle"] == live and digest(live) != record["bundle_sha256"]:
                raise ValueError("Completed learning artifact changed")
        head = old["width"] // old["heads"]
        if (
            type(layers) is not int
            or type(width) is not int
            or not old["layers"] <= layers <= GROWTH_LIMIT["layers"]
            or not old["width"] <= width <= GROWTH_LIMIT["width"]
            or width % head
            or (layers, width) == (old["layers"], old["width"])
        ):
            raise ValueError("Growth only adds layers and width, up to the owner's limit")
        new = dict(old, layers=layers, width=width, heads=width // head)
        folder = home / "growths" / uuid.uuid4().hex
        folder.mkdir(parents=True)
        write(folder / "config.json", new)
        write(folder / "request.json", {"desired": "run"})
        bounded_task(
            "grow",
            ["--bundle", live, "--config", folder / "config.json",
             "--output", folder / "model.npz"],
            folder / "grow.log",
            seconds=max_seconds,
            control_home=folder,
            sandbox_ro=[live.parent],
        )
        if inspect_bundle(folder / "model.npz")[0]["config"] != new:
            raise ValueError("Grown bundle has another architecture")
        sha = digest(folder / "model.npz")
        (home / "starts").mkdir(exist_ok=True)
        target = home / "starts" / (sha + ".npz")
        if target.exists():
            (folder / "model.npz").unlink()
        else:
            (folder / "model.npz").replace(target)
        (home / "configs").mkdir(exist_ok=True)
        for payload in ((home / "config.json").read_bytes(), canonical(new)):
            snapshot = home / "configs" / (hashlib.sha256(payload).hexdigest() + ".json")
            if not snapshot.exists():
                atomic_write(snapshot, payload)
        grown = dict(
            plan,
            config_sha256=hashlib.sha256(canonical(new)).hexdigest(),
            history_rounds=len(state["rounds"]),
            start={"bundle": str(target.relative_to(home)), "sha256": sha, "choice": "grown"},
            grown_from_sha256=read(home / "plan-current.json")["sha256"],
        )
        # The round pending under the old architecture is set aside first: a
        # crash before the plan commit then only costs that round.
        if state.get("current"):
            state.setdefault("set_aside", []).append(state["current"])
        state.update(current=None, phase="ready")
        state.pop("active_training", None)
        state.pop("error", None)
        write(home / "state.json", state)
        save_plan(home, grown)  # the commit; plan_at repairs config.json after it
        atomic_write(home / "config.json", canonical(new))
        return {"config": new, "start": grown["start"],
                "grown_from": {"layers": old["layers"], "width": old["width"]},
                "set_aside": state.get("set_aside", []), "training_started": False}


# Undisclosed audit tasks per subject for a chat takeover (at most 128 in all).
AUDIT_PER_SUBJECT = 16


def _in_use(home, state, plan):
    """(index of the live round or None, live bundle, the bundle it started
    from): the next round continues the live one, a takeover needs both. An
    expert's rebuild started from its start.npz or fresh weights (None)."""
    live = previous_bundle(home, state, plan)
    index = next(
        (i for i in reversed(range(len(state["rounds"])))
         if home / state["rounds"][i]["bundle"] == live),
        None,
    )
    ladder = {} if index is None else state["rounds"][index].get("escalation") or {}
    if "start" in ladder:
        before = live.parent.parent / "start.npz" if ladder["start"] else None
    else:
        before = (
            None if index is None
            else previous_bundle(home, state | {"rounds": state["rounds"][:index]}, plan)
        )
    return index, live, before


def _candidate(home):
    """(kept checkpoint, bundle, training data, initializer) of the newest
    accepted round of a learning home; None before there is one."""
    plan = plan_at(home)
    state = read(home / "state.json")
    index, live, before = _in_use(home, state, plan)
    kept = sorted(live.parent.parent.rglob("*.pt")) if index is not None else []
    if len(kept) != 1 or digest(kept[0]) != state["rounds"][index]["candidate_sha256"]:
        return None
    pinned = (state["rounds"][index].get("escalation") or {}).get("start")
    if pinned and not (before.is_file() and digest(before) == pinned):
        return None  # without its true initializer the registry would refuse the lineage
    return kept[0], live, live.parent.parent / "data.sqlite", before


def takeover(home, state_dir):
    """Owner command (decision 17): offer the newest accepted models (the core
    and every subject expert) to the chat. One audit of curriculum tasks never
    disclosed to any of them (higher levels; tasks of earlier takeovers only
    once the fresh ones run out) goes to the owner's model registry, which
    compares each offer with what answers each subject today and activates it
    where it passes: as a whole, or only for the subjects without regression.
    Where nothing passes, nothing changes. An expert that has seen every task
    of its subject cannot be judged and is not offered."""
    from bisect import bisect_left

    from .lineage import family_hash, parse
    from .modelbundle import bundle_lineage
    from .modeldata import prepare, prompt, split_for
    from .modeldeploy import Registry, subjects_allowed
    from .studydata import planning_audit, routing_audit
    from .studydata import rows as curriculum_rows
    from .textbrain import TextBrain

    home, state_dir = Path(home).resolve(), Path(state_dir).resolve()
    homes = {"Kern": home} | {
        path.parent.name: path.parent for path in sorted(home.glob("experts/*/plan.sha256"))}
    offers = {name: found for name, folder in homes.items() if (found := _candidate(folder))}
    if not offers:
        raise ValueError("No accepted round with a kept candidate yet; let a round finish")
    legacy = state_dir / "text-checkpoints" / read(
        state_dir / "text-checkpoints" / "current.json")["file"]
    limit = TextBrain.decode(legacy.read_bytes()).arch.context
    known = {name: parse(bundle_lineage(offer[1]))[1] for name, offer in offers.items()}
    registry = Registry(state_dir / "demo-config" / "runtime")
    # The registry compares with the models that answer today: what they saw
    # stays out of the audit too, also once a skipped expert's data no longer
    # covers its older rounds.
    active = registry.active()
    known |= {sha: parse(bundle_lineage(registry.root / "assets" / (sha + ".npz")))[1]
              for sha in {v["bundle_sha256"] for v in registry.subjects().values()}
              | ({active["bundle_sha256"]} if active else set())}

    def disclosed(family, names=None):
        value = family_hash(family)
        return any(
            (position := bisect_left(hashes, value)) < len(hashes) and hashes[position] == value
            for name, hashes in known.items() if names is None or name in names
        )

    used_path = home / "takeover-families.json"
    used = set(read(used_path)) if used_path.exists() else set()
    pool: dict[str, dict] = {}
    filler: dict[str, dict] = {}
    levels = range(read(home / "state.json")["level"] + 1, 9)  # the curriculum ends at 8
    # Subject recognition and planning: the held-back rows, as the curriculum
    # shows the rest.
    fitting = [row for row in [r for level in levels for r in curriculum_rows(level)] + list(
        routing_audit()) + list(planning_audit())
        if len((prompt(row["question"], row["domain"]) + row["answer"]).encode()) + 2 <= limit]
    # An expert learns its whole subject: once every audit task of it was in
    # its data, no audit can judge it, and its tasks would leave none for the rest.
    def judgeable(name):
        own = [row["family"] for row in fitting
               if row["domain"] == name and split_for(row["family"]) == "validation"]
        return not own or any(not disclosed(family, {name}) for family in own)

    skipped = {name for name in offers if name != "Kern" and not judgeable(name)}
    for name in skipped:
        del known[name]
    for row in fitting:
        family = row["family"]
        if disclosed(family):
            continue
        if split_for(family) == "validation":  # the split the registry evaluates
            pool.setdefault(row["domain"], {}).setdefault(family, row)
        else:
            filler.setdefault(split_for(family), row)
    chosen = [
        families[family]
        for families in pool.values()
        for family in sorted(families, key=lambda f: f in used)[:AUDIT_PER_SUBJECT]  # fresh first
    ]
    if len(chosen) < 12 or len(filler) < 2:
        raise ValueError("Not enough undisclosed curriculum tasks left for an audit")
    folder = home / "takeovers" / uuid.uuid4().hex
    folder.mkdir(parents=True)
    (folder / "audit.jsonl").write_text("".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in [*filler.values(), *chosen]))
    prepare(folder / "audit.jsonl", folder / "audit.sqlite", read(home / "config.json")["context"])
    results: dict[str, list] = {
        name: [{"skipped": "every task of its subject was in its training data"}]
        for name in sorted(skipped)}
    for name, (candidate, _, data, initializer) in offers.items():
        if name in skipped:
            continue
        whole = registry.active()
        champions = {v["bundle_sha256"] for v in registry.subjects().values()}
        on_old = not whole and any(d not in registry.subjects() for d in pool)
        # One comparison per model that answers some subject today.
        for champion in ([None] if whole or on_old else []) + sorted(champions):
            _log(f"takeover: {name} against {champion or ('active model' if whole else 'old model')}")
            try:
                report = registry.assess(
                    candidate, data, folder / "audit.sqlite",
                    baseline=legacy if champion is None and not whole else None,
                    seconds=1800, initializer_bundle=initializer, champion=champion,
                )
            except (ValueError, RuntimeError) as exc:  # one offer never blocks the others
                results.setdefault(name, []).append({"error": str(exc)[:300]})
                continue
            # A tool for one subject: an expert takes only its own subject. The
            # core takes everything it passes; against a subject's model only
            # that model's subjects can change hands.
            subjects = (champion is not None or not report["passed"]) if name == "Kern" else [name]
            try:
                activated = registry.activate(report["review"], subjects=subjects)
                granted = activated.get("subjects") or sorted(
                    set(report["candidate"]["domains"]) - set(registry.subjects()))
            except ValueError:
                granted = []
            results.setdefault(name, []).append({
                "review": report["review"], "against": champion or report["baseline_kind"],
                "passed_as_a_whole": report["passed"],
                "better_without_regression": subjects_allowed(
                    report, None if name == "Kern" else [name]),
                "activated_subjects": granted,
                "subjects": {
                    subject: {
                        "solved": [old["exact"], report["candidate"]["domains"][subject]["exact"]],
                        "of": old["examples"],
                        "nll": [round(old["nll"], 3),
                                round(report["candidate"]["domains"][subject]["nll"], 3)]}
                    for subject, old in sorted(report["baseline"]["domains"].items())},
            })
    if any("review" in item for items in results.values() for item in items):
        write(used_path, sorted(used | {row["family"] for row in chosen}))  # judged on them
    chat = {"whole_model": bool(registry.active()),
            "subjects": {subject: next((name for name, offer in offers.items()
                                        if digest(offer[0]) == entry["candidate_sha256"]), "?")
                         for subject, entry in sorted(registry.subjects().items())}}
    write(folder / "result.json", {"offers": results, "chat_now": chat})
    return {"audit": str(folder.relative_to(home)), "offers": results, "chat_now": chat}


def command(home, desired):
    home = Path(home).resolve()
    plan_at(home)
    if desired not in ("run", "pause", "stop"):
        raise ValueError("Invalid learning command")
    write(home / "request.json", {"desired": desired})
    state = read(home / "state.json")
    if state.get("current"):
        folder = (home / state["current"]).resolve()
        if not folder.is_relative_to(home / "rounds"):
            raise ValueError("Round escaped learning home")
        active = (
            home / state.get("active_training", str(folder / "training"))
        ).resolve()
        if not active.is_relative_to(folder):
            raise ValueError("Active trainer escaped its round")
        if (active / "plan.json").is_file():
            train_command(active, desired)
    for expert in sorted((home / "experts").glob("*/plan.sha256")):
        try:  # their rounds run inside this supervisor
            command(expert.parent, desired)
        except (OSError, ValueError, KeyError) as exc:  # the others still get it
            _log(f"wish not delivered to expert {expert.parent.name}: {str(exc)[:200]}")


def workflow_sockets(home, plan):
    """Workflow tasks ask the USD for approvals: only the socket the profile
    names is bound into their sandbox."""
    from .learningflows import profile_at

    profile = profile_at(home, plan)
    socket = Path(profile["usd_socket"]) if profile and profile.get("usd_socket") else None
    return [socket.resolve()] if socket and socket.is_socket() else []


def bounded_task(
    operation,
    args,
    log,
    seconds=120,
    control_home=None,
    sandbox_rw=None,
    sandbox_ro=None,
    need_bytes=0,
    trainer_control=None,
    soft_limit=True,
):
    """One fixed task in the resource-controlled child, supervised here.

    Decision 14: memory never fails a task. Over the hard 50 % budget the
    tree is killed, an allocator exit (75) or a confirmed cgroup OOM kill
    counts the same, and with ``trainer_control`` (a trainer's control dir)
    the soft limit first asks it to checkpoint and stop (``soft_limit``:
    callers disarm it right after a soft deferral, so a run that fits under
    the hard limit finishes); all of these raise ResourceDeferred, so
    callers wait and continue from the last checkpoint.
    With ``trainer_control`` an owner stop and the end of the time budget are
    cooperative too (checkpoint, then stop). While the child still waits in the launcher (compute lease, free RAM) the time
    budget does not run.
    """
    host = hardware()
    memory = int(host["ram_bytes"] * 0.5) - max(
        64 * 1024**2, process_usage(os.getpid())["rss_bytes"] + 32 * 1024**2
    )
    # Every task is confined (decision 16); by default it writes only in the
    # home that controls it, which holds all of its inputs and outputs.
    sandbox_rw = sandbox_rw or [Path(control_home or Path(log).parent).resolve()]
    from stat import S_ISREG

    # O_NOFOLLOW: a log in a sandbox-writable folder may be a planted link.
    descriptor = os.open(
        log, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600
    )
    with os.fdopen(descriptor, "ab") as stream:
        if not S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError(f"Task log is not a regular file: {log}")
        child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "ugin.resourcechild",
                "--operation",
                operation,
                *map(str, args),
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=dict(
                os.environ,
                UGIN_RESOURCE_RAM_BYTES=str(memory),
                # A frozen (throttled) task must not outlive its supervisor.
                UGIN_DEATH_SIGNAL="KILL",
                **(
                    {"UGIN_RESOURCE_NEED_BYTES": str(int(need_bytes))}
                    if need_bytes
                    else {}
                ),
                UGIN_SANDBOX_RW=os.pathsep.join(map(str, sandbox_rw)),
                # Read-only inputs (e.g. data under /tmp, which the sandbox
                # replaces with a private tmpfs).
                **(
                    {"UGIN_SANDBOX_RO": os.pathsep.join(map(str, sandbox_ro))}
                    if sandbox_ro
                    else {}
                ),
            ),
        )
        frozen_pids: set[int] = set()

        def signal_group(action):
            try:
                os.killpg(child.pid, action)
            except ProcessLookupError:
                pass

        try:
            deadline = time.monotonic() + seconds
            quota = CPUQuota(host["cpu_capacity"])
            thermal = ThermalGuard(gpu="cuda" in map(str, args))
            held = False  # owner or thermal pause froze the tree at least once
            frozen = False
            thaw_at = 0.0
            scope = ScopeMemory(child.pid)
            soft_since = stop_since = None  # cooperative stops (trainer_control)
            stop_reason = ""
            previous = None
            while child.poll() is None:
                now = time.monotonic()
                if previous is not None and launching(child.pid):
                    deadline += now - previous  # not started yet: budget waits
                previous = now
                hot, changed = thermal.update(now)
                if changed:
                    # Parent-side note in the task log; the time budget keeps
                    # running, so a long thermal pause ends as a stop.
                    stream.write(
                        (
                            f"[ugin thermal] {'pause' if hot else 'resume'} at "
                            f"{max(thermal.readings):.1f} degC\n"
                        ).encode()
                    )
                    stream.flush()
                desired = (
                    read(Path(control_home) / "request.json")["desired"]
                    if control_home
                    else "run"
                )
                if desired not in ("run", "pause", "stop"):
                    raise ValueError("Invalid curriculum control command")
                ending = (
                    "Owner stopped curriculum postprocessing"
                    if desired == "stop"
                    else "Curriculum task exhausted its time budget"
                    if now >= deadline
                    else None
                )
                if ending and trainer_control and stop_since is None:
                    # The trainer saves a checkpoint at its next update.
                    write(Path(trainer_control) / "control.json", {"desired": "stop"})
                    stop_since, stop_reason = now, ending
                if ending and (stop_since is None or now - stop_since >= 15):
                    raise InterruptedError(stop_reason if stop_since else ending)
                try:
                    usage = process_tree_usage(child.pid)
                except (FileNotFoundError, ProcessLookupError):
                    break
                scope.sample()
                if usage["rss_bytes"] > memory:
                    # Hard boundary: the finally block kills the whole tree.
                    raise ResourceDeferred(
                        "memory_oom", "Curriculum task exceeded the fixed RAM budget"
                    )
                if (
                    trainer_control
                    and soft_limit
                    and soft_since is None
                    and usage["rss_bytes"] > memory * SOFT_MEMORY_FRACTION
                ):
                    write(Path(trainer_control) / "control.json", {"desired": "stop"})
                    soft_since = now
                    stream.write(b"[ugin limits] soft RAM limit: checkpoint and stop\n")
                    stream.flush()
                if soft_since is not None and now - soft_since >= 30:
                    raise ResourceDeferred(
                        "memory_soft", "Trainer did not stop at the soft RAM limit"
                    )
                delay = quota.sample(usage["cpu_seconds"])
                # Heat and the CPU share still freeze a stopping trainer (an
                # owner pause does not: it may save); a stop that cannot finish
                # in time ends with the kill in the finally block.
                should_freeze = (
                    (desired == "pause" and stop_since is None) or hot or delay > 0.02
                )
                held = held or desired == "pause" or hot
                if frozen and not should_freeze and now >= thaw_at:
                    for pid in frozen_pids:
                        try:
                            os.kill(pid, signal.SIGCONT)
                        except ProcessLookupError:
                            pass
                    signal_group(signal.SIGCONT)
                    frozen = False
                    frozen_pids.clear()
                elif not frozen and should_freeze:
                    frozen_pids = set(usage["pids"])
                    signal_group(signal.SIGSTOP)
                    for pid in frozen_pids:
                        try:
                            os.kill(pid, signal.SIGSTOP)
                        except ProcessLookupError:
                            pass
                    frozen = True
                    thaw_at = now + min(delay, 1)
                if frozen:
                    for pid in set(usage["pids"]) - frozen_pids:
                        try:
                            os.kill(pid, signal.SIGSTOP)
                        except ProcessLookupError:
                            pass
                        frozen_pids.add(pid)
                time.sleep(0.1)
            code = child.wait()
            if stop_since is not None:
                raise InterruptedError(stop_reason)
            cause = memory_exit(code, scope) if code else None
            if cause is None and soft_since is not None and code == 0:
                trainer = Path(trainer_control) / "trainer.json"
                # Written in a sandbox-writable dir: no link, no FIFO, small.
                info = os.lstat(trainer) if trainer.is_file() else None
                if (
                    info is None
                    or not S_ISREG(info.st_mode)
                    or info.st_size > 1024**2
                    or read(trainer).get("state") != "completed"
                ):
                    cause = "memory_soft"
            if cause:
                raise ResourceDeferred(
                    cause, f"Learning task paused by the RAM limit ({cause}); see {log}"
                )
            if code:
                if held:
                    # Nested watchdogs (sandbox deadlines, subprocess timeouts)
                    # keep counting while the tree is frozen, so the cause of a
                    # failure after a pause is ambiguous: stop (retry later)
                    # instead of recording an error, and keep the evidence.
                    raise InterruptedError(
                        f"Learning task exited with {code} after an owner/thermal "
                        f"pause; inspect {log}"
                    )
                raise RuntimeError("Learning task failed; inspect " + str(log))
        finally:
            if child.poll() is None:
                try:
                    descendants = process_tree_usage(child.pid)["pids"]
                except (FileNotFoundError, ProcessLookupError):
                    descendants = []
                for pid in set(descendants) | frozen_pids:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                signal_group(signal.SIGKILL)
                child.wait()


def choose_rate(rounds):
    from .research_goals import GoalPolicy

    policy = GoalPolicy([str(rate) for rate in RATES])
    for row in rounds:
        gain = max(0, min(1, row["relative_nll_gain"]))
        policy.observe(str(row["lr"]), round(gain * 1000), 1000)
    return float(policy.choose())


def prepare_round(home, state, plan):
    folder = home / "rounds" / uuid.uuid4().hex
    folder.mkdir()
    rows, knowledge, approvals = round_data(home, state, plan, folder)
    data = folder / "data.sqlite"
    base_sha = digest(data)
    try:
        ladder = escalation(home, state, plan, base_sha)
    except Exception as exc:  # the ladder never stops learning: an ordinary round
        ladder = None
        _log(f"escalation ignored: {type(exc).__name__}: {str(exc)[:200]}")
    if ladder:
        source = folder / "source.jsonl"
        base_text = source.read_text()
        try:
            ladder = escalate(home, plan, folder, rows, ladder)
        except Exception as exc:  # the ladder never stops learning: an ordinary round
            ladder = None
            _log(f"escalation failed: {type(exc).__name__}: {str(exc)[:200]}")
            (folder / "start.npz").unlink(missing_ok=True)
            if not data.is_file() or digest(data) != base_sha:
                from .modeldata import prepare

                source.write_text(base_text)
                data.unlink(missing_ok=True)
                prepare(source, data, read(home / "config.json")["context"])
    rate = choose_rate(state["rounds"])
    previous = state["rounds"][-1] if state["rounds"] else None
    previous_report = read(home / previous["report"]) if previous else None
    kept = previous is not None and not previous.get("accepted", True)
    if kept:  # owner 23.11.2026 (5): the kept model's shortfalls, as observe_topics/expert_subject
        previous_report = {**previous_report, "strata": previous_report.get("baseline_strata"),
                           "candidate": previous_report["baseline"]}
    try:
        unresponsive = unresponsive_domains(home, state, plan)
    except Exception as exc:  # decision 14 hooks never stop learning
        unresponsive = frozenset()
        _log(f"focus history ignored: {type(exc).__name__}: {str(exc)[:200]}")
    focus, focus_reason = choose_focus(home, state, previous_report, rows, unresponsive)
    if kept:
        focus_reason += " (behaltenes Modell; die letzte Runde wurde abgelehnt)"
    initializer = previous_bundle(home, state, plan)
    if ladder and "start" in ladder:
        initializer = folder / "start.npz" if ladder["start"] else None
    if plan.get("strategy_mode") != "controlled":
        init_training(
            folder / "training",
            home / "config.json",
            data,
            initializer=initializer,
            lr=rate,
            focus_domain=focus,
            **round_training(dict(plan, steps=ladder["steps"]) if ladder else plan, folder),
        )
    write(
        folder / "round.json",
        {
            "level": state["level"],
            "lr": rate,
            "data_sha256": digest(data),
            "focus_domain": focus,
            "focus_reason": focus_reason,
            "research_approvals": approvals,
            "knowledge": knowledge,
            "review_limit": review_limit(rows),
            **({"base_data_sha256": base_sha, "escalation": ladder} if ladder else {}),
        },
    )
    return folder


def round_data(home, state, plan, folder):
    """The curriculum rows of the current level plus approved research and
    knowledge rows, prepared as folder/data.sqlite (source.jsonl beside it)."""
    from .modeldata import prepare
    from .studydata import rows as curriculum_rows

    context = read(home / "config.json")["context"]
    rows = curriculum_rows(state["level"], context=context, planning=(
        state.get("planning_stage", 0), state.get("planning_practice", 0)))
    from .learningflows import research_rows

    additions, approvals = research_rows(home, plan)
    seen = {row["question"].casefold().strip(): row for row in rows}
    for row in additions:
        normalized = row["question"].casefold().strip()
        if normalized in seen:
            if (seen[normalized]["answer"], seen[normalized]["family"]) != (
                row["answer"],
                row["family"],
            ):
                raise ValueError(
                    "Conflicting approved research observations; revoke or correct them before training"
                )
            continue
        rows.append(row)
        seen[normalized] = row
    if plan.get("subject"):
        rows = [row for row in rows if row["domain"] == plan["subject"]]
    base = rows
    rows, knowledge = knowledge_rows(home, state["level"], rows, context, folder)
    source = folder / "source.jsonl"
    data = folder / "data.sqlite"
    for attempt in (rows, base):
        source.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in attempt)
        )
        try:
            prepare(source, data, context)
            break
        except ValueError as exc:
            if attempt is base:
                raise
            # Added knowledge must never stop learning: this round goes without.
            _log(f"knowledge rows rejected, round without them: {str(exc)[:200]}")
            data.unlink(missing_ok=True)
            (folder / "knowledge.json").unlink(missing_ok=True)
            knowledge.update(extra={}, facts=0, rows=0, snapshot_sha256=None)
            knowledge["errors"].append("prepare: " + str(exc)[:200])
    return attempt, knowledge, approvals


# Decision 14 hooks. topics.json and the fact base change outside the plan;
# what a round used is pinned by its data_sha256 and knowledge.json. Neither
# may ever stop learning: any failure is logged and the round goes on without.
REVIEW_LIMIT, REVIEW_PER_DOMAIN = 48, 16
# Level gate: per domain at least this many answerable review items, 80 % of
# them and of the domain's taught facts (recall) exact; then the sealed split.
GATE_DOMAINS = ("Mathematik", "Physik", "Programmierung", "Sprache", "Logik", "Forschung")
GATE_MIN_EXAMPLES = 8
# Owner 23.11.2026 (8): while the newest EXPLORE_INVALID_STREAK explorations
# produced no valid research proposal, a rejected round explores only every
# EXPLORE_EVERY-th round as a probe. Homes with workflows or a research
# reference read the exploration output and keep it every round.
EXPLORE_INVALID_STREAK, EXPLORE_EVERY = 3, 10


def exploration_due(home, state, plan, accepted):
    if accepted or plan.get("workflow_sha256") or plan.get("research_reference_sha256"):
        return True
    explored = [r for r in state["rounds"] if r.get("exploration_report")]
    if len(explored) < EXPLORE_INVALID_STREAK or any(
            read(home / r["exploration_report"])["research_generation"]["status"]
            != "invalid_generation" for r in explored[-EXPLORE_INVALID_STREAK:]):
        return True
    since = next(n for n, r in enumerate(reversed(state["rounds"])) if r.get("exploration_report"))
    return since >= EXPLORE_EVERY - 1


# Owner 23.11.2026 (4, changed): an expert is never paused. After
# ESCALATE_AFTER rejected rounds on the same data its rounds climb a ladder:
# practice rows of the types its kept model fails plus more steps (1), the
# same from the core's live model (2), from fresh weights (3), then 1 again.
# An ordinary round after three such rejections was accepted in 2 of 30 cases.
ESCALATE_AFTER = 3
STAGE_STEPS = (1, 2, 2, 3)  # step multiplier per stage
STAGE_NAMES = ("", "härter", "neu aus dem Kern", "neu von Grund auf")
WEAK_SHARE = 0.8  # review_gate's threshold


def _base_data(home, record):
    """data.sqlite digest of a recorded round before any practice rows."""
    try:
        meta = read((home / record["bundle"]).parent.parent / "round.json")
    except (OSError, ValueError, KeyError):
        return None
    return meta.get("base_data_sha256", meta.get("data_sha256"))


def escalation(home, state, plan, base_sha):
    """The ladder step of the next expert round, None for an ordinary one.
    Derived from the history alone: the newest rejected rounds of the plan
    window on the same base data (all from the current kept model; adopting
    a newer core resets the window). Legacy rounds count as stage 0."""
    if not plan.get("subject"):
        return None
    run = []  # newest first
    for record in reversed(state["rounds"][plan.get("history_rounds", 0):]):
        if record.get("accepted", True) or _base_data(home, record) != base_sha:
            break
        run.append(record)
    stage = count = 0
    for record in reversed(run):
        found = (record.get("escalation") or {}).get("stage", 0)
        stage, count = found, (count + 1 if found == stage else 1)
    if count >= ESCALATE_AFTER:
        stage = stage % (len(STAGE_STEPS) - 1) + 1
    if not stage:
        return None
    report = read(home / run[0]["report"])
    types = report.get("baseline_strata", {}).get("validation", {}).get("types", {})

    def share(kind):
        return types[kind]["exact"] / types[kind]["examples"]

    missed = [k for k, v in types.items()
              if v.get("reachable") and v.get("examples") and v["exact"] < v["examples"]]
    weak = [k for k in missed if share(k) < WEAK_SHARE] or missed
    return {"stage": stage, "rejected": len(run),
            "generation": 1 + sum(1 for r in state["rounds"]
                                  if (r.get("escalation") or {}).get("stage")),
            "types": sorted(weak, key=lambda k: (share(k), k)),
            "steps": plan["steps"] * STAGE_STEPS[stage]}


def _core_live(home):
    """The live model of the core an expert home belongs to, None without one."""
    core = home.parent.parent
    if home.parent.name != "experts" or not (core / "plan.sha256").is_file():
        return None
    return previous_bundle(core, read(core / "state.json"), plan_at(core))


def escalate(home, plan, folder, rows, ladder):
    """Adds the practice rows of the ladder step to the round's data, copies
    the start of a rebuild (rounds/<id>/start.npz, pinned by its digest;
    None: fresh weights) and writes the reason."""
    from .modeldata import family_type, prepare
    from .studydata import expert_practice

    context = read(home / "config.json")["context"]
    source, data = folder / "source.jsonl", folder / "data.sqlite"
    try:
        extra = expert_practice(plan["subject"], ladder["types"], ladder["generation"], rows, context)
    except Exception as exc:  # practice never stops learning
        extra = []
        _log(f"expert practice ignored: {type(exc).__name__}: {str(exc)[:200]}")
    if extra:
        base_text = source.read_text()
        source.write_text(base_text + "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in extra))
        data.unlink()
        try:
            prepare(source, data, context)
        except ValueError as exc:
            _log(f"expert practice rejected, round without it: {str(exc)[:200]}")
            source.write_text(base_text)
            data.unlink(missing_ok=True)
            prepare(source, data, context)
            extra = []
    ladder["practice_rows"] = len(extra)
    if ladder["stage"] >= 2:
        core = None
        if ladder["stage"] == 2:
            try:
                core = _core_live(home)
            except Exception as exc:  # then from fresh weights
                _log(f"core model not readable: {type(exc).__name__}: {str(exc)[:200]}")
        if core:
            shutil.copyfile(core, folder / "start.npz")
        ladder["start"] = digest(folder / "start.npz") if core else None
    covered = {family_type(row["family"]) for row in extra}
    practice = (f"{len(extra)} Übungsaufgaben zu {', '.join(k for k in ladder['types'] if k in covered)}"
                if extra else "ohne Übungsaufgaben")
    ladder["reason"] = (
        f"{ladder['rejected']} abgelehnte Runden mit gleichen Daten und gleichem Modell: "
        f"{STAGE_NAMES[ladder['stage']]} ({ladder['steps']} Schritte, {practice}"
        + ("; kein Kernmodell, frische Gewichte" if ladder["stage"] == 2 and not ladder["start"]
           else "") + ")")
    _log(f"expert {plan['subject']}: {ladder['reason']}")
    return ladder


def _log(message):
    print("[ugin learningplan] " + message, file=sys.stderr, flush=True)


def knowledge_rows(home, level, rows, context, folder):
    """Merge prerequisite practice for open wishes and rows from verified facts."""
    from . import extradata, topics
    from .knowledgedata import merge

    info = {"extra": {}, "facts": 0, "rows": 0, "skipped": 0, "snapshot_sha256": None, "errors": []}
    try:
        wanted = []
        for wish in topics.status(home)["wishes"]:
            if wish["status"] != "mastered":
                wanted += [p["name"] for p in wish["prerequisites"]] + [wish["name"]]
        for name in dict.fromkeys(wanted):
            if extradata.available(name):
                rows, skipped = merge(rows, extradata.rows(name, level), context)
                info["extra"][name] = sum(r["domain"] == name for r in rows)
                info["skipped"] += len(skipped)
    except Exception as exc:
        info["errors"].append(f"topics: {type(exc).__name__}: {str(exc)[:200]}")
    try:
        facts = verified_facts()
        if facts is not None:
            from .knowledgedata import rows as fact_rows

            built = fact_rows(facts, context, existing_questions=rows)
            rows, skipped = merge(rows, built["rows"], context)
            info.update(facts=len(built["snapshot"]), rows=len(built["rows"]) - len(skipped),
                        snapshot_sha256=built["snapshot_sha256"])
            info["skipped"] += len(skipped)
            atomic_write(folder / "knowledge.json", canonical(
                {"snapshot": built["snapshot"], "dropped": built["dropped"], "skipped": skipped}))
    except Exception as exc:
        info["errors"].append(f"factbase: {type(exc).__name__}: {str(exc)[:200]}")
    for error in info["errors"]:
        _log("knowledge ignored this round: " + error)
    return rows, info


def verified_facts():
    """Facts of the shared fact base (UGIN_HOME only; never created here)."""
    if not os.environ.get("UGIN_HOME"):
        return None
    from .factbase import FactBase, default_path

    path = default_path()
    if not path.is_file():
        return None
    facts = FactBase(path, defaults=None)
    try:
        return facts.verified_facts()
    finally:
        facts.close()


# Owner 23.11.2026 (5b): a domain whose own review items did not grow in its
# last FOCUS_TRIES focus rounds on the current start yields the focus.
FOCUS_TRIES = 3


def own_gain(report, domain):
    c, b = (review_gate(report, [domain], 0, 0.0, side)["domains"][domain]
            for side in ("candidate", "baseline"))
    return c["reachable_exact"] + c["recall_exact"] - b["reachable_exact"] - b["recall_exact"]


def unresponsive_domains(home, state, plan):
    """An accepted round changes the start, so the exclusions reset with it."""
    tries = {}
    for _, record in same_start(home, state, plan):
        d = record.get("focus_domain")
        if d and len(tries.setdefault(d, [])) < FOCUS_TRIES:
            tries[d].append(own_gain(read(home / record["report"]), d))
    return frozenset(d for d, g in tries.items() if len(g) == FOCUS_TRIES and max(g) <= 0)


def choose_focus(home, state, previous_report, rows, unresponsive=frozenset()):
    """topics.next_focus; the max-NLL pick stays the fallback. Always a domain with train rows."""
    from . import topics
    from .modeldata import split_for

    train = {r["domain"] for r in rows if split_for(r["family"]) == "train"}
    try:
        return topics.next_focus(home, state, previous_report, train, unresponsive=unresponsive)
    except Exception as exc:
        _log(f"topics.json ignored: {type(exc).__name__}: {str(exc)[:200]}")
    domains = (previous_report or {}).get("candidate", {}).get("domains", {})
    scored = [d for d in domains if d in train]
    if not scored:
        return None, "Themenliste nicht lesbar; kein Schwerpunkt ohne frühere Prüfung"
    focus = max(scored, key=lambda d: domains[d]["nll"])
    return focus, "Themenliste nicht lesbar; schwächstes Fach der letzten Prüfung: " + focus


def train_evaluation(folder):
    """The round's one evaluation of a balanced train sample (last step)."""
    for path in sorted((folder / "training" / "attempts").glob("*/metrics.jsonl")):
        for line in path.read_text().splitlines():
            if '"train"' in line:
                with contextlib.suppress(ValueError):
                    values = json.loads(line)["train"]
                    return {"nll": values["nll"], "examples": values["examples"]}
    return None


# Owner decision 18 (16.11.2026, extended on 18.11.2026): planning, the
# core's new skill, may cost up to SKILL_SLACK review points in total when
# it clearly grows: at least SKILL_SHARE more of every held-out planning
# step solved (reports from before: SKILL_GAIN more of the review's items).
SKILL_SLACK, SKILL_GAIN, SKILL_SHARE = 5, 2, 0.02
# Owner 23.11.2026 (6): after this many rejected core rounds on identical
# start and data, the next round gets new planning practice chains; 0 = off.
PRACTICE_AFTER_REJECTIONS = 4


def practice_due(home, rounds, plan):
    recent = rounds[plan.get("history_rounds", 0):]
    if (plan.get("subject") or not PRACTICE_AFTER_REJECTIONS
            or len(recent) < PRACTICE_AFTER_REJECTIONS):
        return False
    recent = recent[-PRACTICE_AFTER_REJECTIONS:]
    inputs = {round_inputs(home, r) for r in recent}
    return (not any(r.get("accepted", True) for r in recent)
            and len(inputs) == 1 and None not in next(iter(inputs)))


def acceptance_of(report):
    """The next round starts from this candidate only if it solves more
    answerable review items (validation plus recall) than its baseline, or
    as many with a validation NLL that is not worse, or (decision 18)
    clearly more planning steps at a cost of at most SKILL_SLACK points."""
    from .verbund import PLANNING

    new, old = review_score(report), review_score(report, "baseline")
    nll, base = report["candidate"]["nll"], report["baseline"]["nll"]

    def planned(side):
        return (report[side]["domains"].get(PLANNING) or {}).get("exact") or 0

    if measured := report.get("planning"):
        gain = measured["candidate"] - measured["baseline"]
        needed = max(SKILL_GAIN, math.ceil(SKILL_SHARE * measured["examples"]))
    else:
        gain, needed = planned("candidate") - planned("baseline"), SKILL_GAIN
    accepted = new > old or (new == old and nll <= base) or (
        gain >= needed and new >= old - SKILL_SLACK)
    return accepted, {"score": new, "baseline_score": old, "nll": nll, "baseline_nll": base,
                      "planning_gain": gain, "planning_needed": needed}


def planning_stage(home, state, report, checkpoint, data, review_dir, deadline, device):
    """Owner, 18.11.2026: once the core solves every held-out planning step,
    the sealed ones show whether it really can. Then the next round adds the
    harder chains of the next stage, otherwise new chains to practise on
    (applied once the round is recorded)."""
    from .studydata import PLANNING_STAGES
    from .verbund import PLANNING

    sealed = review_dir / "planning-sealed.json"
    bounded_task(  # every sealed planning row: on the review's device, not the CPU
        "evaluate",
        ["--checkpoint", checkpoint, "--data", data, "--split", "sealed",
         "--domain", PLANNING, "--device", device, "--output", sealed],
        review_dir / "planning-sealed.log",
        control_home=home,
        seconds=max(1, int(deadline - time.monotonic())),
    )
    found = read(sealed)
    if found["exact"] < found["examples"]:
        outcome = "practice"
    elif state.get("planning_stage", 0) < PLANNING_STAGES:
        outcome = "harder"
    else:
        outcome = "highest stage"  # shortcut: no harder chains past stage 1 yet; new ones need the owner
    return {"validation": [report["planning"]["candidate"], report["planning"]["examples"]],
            "sealed": [found["exact"], found["examples"]], "outcome": outcome,
            "report": str(sealed.relative_to(home)), "report_sha256": digest(sealed)}


# Recorded rounds whose model stays on disk (62 MB each once grown); records,
# reports and logs of every round stay for good.
KEEP_MODELS = 20


def thin(home, state, plan):
    """Bounded disk use: the models of the rounds before the newest
    KEEP_MODELS go, unless the next round or a takeover still needs one (the
    live model and the one it started from). Plans with real rounds only: an
    old plan's upgrade still chooses among all its models."""
    if plan.get("schema", 1) < 2:
        return
    needed = _in_use(home, state, plan)[1:]
    for record in state["rounds"][:-KEEP_MODELS]:
        if home / record["bundle"] not in needed:
            (home / record["bundle"]).unlink(missing_ok=True)


def prune(folder, keep=None):
    """A recorded round keeps its bundle, reports and logs. Its checkpoints
    and start copies go (hundreds of MB each once the model has grown),
    except ``keep``: the checkpoint of the newest accepted round, which the
    owner's takeover check (modeldeploy assess) needs as its candidate, and
    with it a rebuild's start.npz, the initializer that check trusts."""
    for base, _, names in os.walk(folder):  # never follows links
        for name in names:
            path = os.path.join(base, name)
            if path != str(keep) and (
                name.endswith(".pt") or name in ("initialize.npz", "initial.npz")
                or (name == "start.npz" and keep is None)
            ):
                os.unlink(path)


def follow_core(home, state, plan, expert, own, max_seconds):
    """Decision 17: an expert continues from the core's live model once that
    solves more of the expert's own review than the expert does (as many
    with a validation NLL that is not worse also counts). Compared once per
    core model, on the data of the expert's newest round; the expert's
    rounds stay as history, like after ``grow``."""
    own_plan = plan_at(expert)
    live, own_live = previous_bundle(home, state, plan), previous_bundle(expert, own, own_plan)
    if not own["rounds"] or live is None or own_live is None:
        return
    sha = digest(live)
    if sha in (own_plan.get("core_sha256"), own_plan.get("initialize_sha256")):
        return
    folder = expert / "follows" / uuid.uuid4().hex
    folder.mkdir(parents=True)
    bounded_task(
        "lesson-review",
        ["--checkpoint", live, "--baseline", own_live, "--output", folder / "report.json",
         "--data", (expert / own["rounds"][-1]["bundle"]).parent.parent / "data.sqlite",
         "--limit", REVIEW_LIMIT, "--device", plan["device"]],
        folder / "review.log",
        control_home=expert,
        seconds=max_seconds,
        sandbox_ro=[live.parent],
    )
    better, verdict = acceptance_of(read(folder / "report.json"))
    changed = dict(own_plan, core_sha256=sha)
    if better:
        (expert / "starts").mkdir(exist_ok=True)
        target = expert / "starts" / (sha + ".npz")
        if not target.exists():
            shutil.copyfile(live, target)
        changed.update(
            history_rounds=len(own["rounds"]),
            start={"bundle": str(target.relative_to(expert)), "sha256": sha, "choice": "core"},
        )
    save_plan(expert, changed)
    if better:  # only now: the plan no longer names an earlier core model
        for old in (expert / "starts").glob("*.npz"):
            if old != target:
                old.unlink()
    _log(f"expert {expert.name}: core {verdict['score']} vs own {verdict['baseline_score']}"
         + (", continues from the core" if better else ", keeps its own model"))


def expert_subject(home, state):
    """Decision 17: the core notices what needs more training. Two of three
    expert rounds go to the subject whose model leaves the largest share of
    its review unsolved (its expert's last review, else the core's), never
    the same subject twice in a row; every third round goes by turns, so no
    subject waits forever."""
    turn = state.get("expert_turn", 0)
    if turn % 3 == 2:
        return GATE_DOMAINS[turn // 3 % len(GATE_DOMAINS)]

    def unsolved(subject):
        expert = home / "experts" / subject
        own = read(expert / "state.json")["rounds"] if (expert / "state.json").is_file() else []
        for folder, rounds in ((expert, own), (home, state["rounds"])):
            if rounds:
                side = "candidate" if rounds[-1].get("accepted", True) else "baseline"
                found = review_gate(read(folder / rounds[-1]["report"]), [subject], 0, 0.0, side)
                found = found["domains"][subject]
                total = found["reachable"] + found["recall"]
                solved = found["reachable_exact"] + found["recall_exact"]
                return 1 - solved / total if total else 1.0
        return 1.0  # nothing measured yet

    return max((s for s in GATE_DOMAINS if s != state.get("expert_last")), key=unsolved)


def expert_round(home, state, plan, subject, max_seconds):
    """Decision 17: one round of the expert of ``subject``.

    An expert is an own learning home under experts/<subject>: it started
    from the core's live model, sees its whole subject (every level) and
    nothing else, and accepts a round by that subject's review. True once its round is recorded (or there is
    nothing to specialise yet), False after a stop or the end of the time."""
    expert = home / "experts" / subject
    if not (expert / "plan.sha256").is_file():
        live = previous_bundle(home, state, plan)
        if live is None:
            return True
        (home / "experts").mkdir(exist_ok=True)
        initialize_directory(
            initialize, expert, rounds=1, steps=plan["steps"], max_level=plan["max_level"],
            device=plan["device"], config=home / "config.json",
            strategy_mode=plan["strategy_mode"], meta_steps=plan["meta_steps"],
            initializer=live, batch=plan["batch"], subject=subject,
        )
    while True:  # the core's wish is the expert's wish, also if it just changed
        desired = read(home / "request.json")["desired"]
        command(expert, desired)
        if read(home / "request.json")["desired"] == desired:
            break
    own = read(expert / "state.json")
    if not own.get("current"):
        # A specialist knows its whole subject (every level): it can solve
        # kinds of task the core has not reached yet.
        level = plan["max_level"]
        if own["level"] != level:
            own["level"] = level
            write(expert / "state.json", own)
        try:
            follow_core(home, state, plan, expert, own, max_seconds)
        except InterruptedError:  # owner stop or end of the time: next run
            return False
        if len(own["rounds"]) >= plan_at(expert)["rounds"]:
            extend(expert, 1)
    return len(run(expert, max_seconds)["rounds"]) > len(own["rounds"])


def review_limit(rows):
    """The lesson review covers every domain (balanced), so it grows with them."""
    return max(REVIEW_LIMIT, REVIEW_PER_DOMAIN * len({r["domain"] for r in rows}))


def observe_topics(home, record, report):
    from . import topics

    # A rejected candidate is not continued: progress is the kept model's.
    side = "candidate" if record.get("accepted", True) else "baseline"
    try:
        topics.observe(home, record, report[side]["domains"])
    except Exception as exc:
        _log(f"topic progress not recorded: {type(exc).__name__}: {str(exc)[:200]}")


def remember(home, record, report):
    from .knowledge import Knowledge
    from .store import Store

    store = Store(home / "memory.sqlite")
    try:
        key = "Lernrunde " + record["candidate_sha256"]
        knowledge = Knowledge(store)
        summary = {
            "level": record["level"],
            "lr": record["lr"],
            "nll_gain": report["nll_gain"],
            "errors": report["error_observations"],
            "scope": report["scope"],
            "focus_domain": record.get("focus_domain"),
            "focus_reason": record.get("focus_reason"),
            "strategy_selection": record.get("strategy_selection"),
        }
        if record.get("exploration_report"):
            observation = read(home / record["exploration_report"])
            summary["exploration"] = {
                "generation_status": observation["research_generation"]["status"],
                "reference_reviews": [
                    r["status"] for r in observation["research_reviews"]
                ],
                "selected_architecture": observation["architecture_search"]["selected"],
            }
        source = "review-sha256:" + record["report_sha256"]
        if not any(c["source"] == source for c in knowledge.lookup(key)["claims"]):
            knowledge.add(key, "Lernbeobachtung", json.dumps(summary), source)
    finally:
        store.db.close()


# Decision 14: waiting for free RAM between attempts (doubling, capped).
MEMORY_BACKOFF_SECONDS = (30, 600)


def run(home, max_seconds=86400):
    """Owner-started supervisor; a RAM limit pauses it, it never ends it.

    A ResourceDeferred from any stage sets phase "waiting_for_memory", waits
    with backoff (owner pause and stop still apply) and continues the same
    round, which stays in ``state.current``: training resumes from its
    checkpoint, review/export simply run again.
    """
    if type(max_seconds) is not int or not 1 <= max_seconds <= 86400:
        raise ValueError("Invalid learning run deadline")
    home = Path(home).resolve()
    plan_at(home)
    from .flowlock import exclusive

    with (home / "learning.lock").open("a+") as lock:
        try:
            exclusive(lock)
        except OSError:
            raise RuntimeError("Learning supervisor already running") from None
        deadline = time.monotonic() + max_seconds
        deferrals, completed = 0, None
        while True:
            try:
                return _run_locked(home, max(1, int(deadline - time.monotonic())))
            except ResourceDeferred as exc:
                state = read(home / "state.json")
                if completed != len(state["rounds"]):  # progress since: start over
                    deferrals, completed = 0, len(state["rounds"])
                deferrals += 1
                pause = min(
                    MEMORY_BACKOFF_SECONDS[1],
                    MEMORY_BACKOFF_SECONDS[0] * 2 ** (deferrals - 1),
                )
                retry_at = time.monotonic() + pause
                state.update(
                    phase="waiting_for_memory",
                    memory_deferral={
                        "reason": exc.reason,
                        "count": deferrals,
                        "retry_in_seconds": pause,
                        "detail": str(exc)[:300],
                    },
                )
                write(home / "state.json", state)
                while True:
                    desired = read(home / "request.json")["desired"]
                    if desired == "stop" or time.monotonic() >= deadline:
                        state["phase"] = "stopped"
                        state["stop_reason"] = (
                            "Owner stop while waiting for free RAM"
                            if desired == "stop"
                            else "Learning time budget ended while waiting for free RAM"
                        )
                        write(home / "state.json", state)
                        return state
                    phase = "paused" if desired == "pause" else "waiting_for_memory"
                    if state["phase"] != phase:
                        state["phase"] = phase
                        write(home / "state.json", state)
                    if desired == "run" and time.monotonic() >= retry_at:
                        break
                    time.sleep(1)


def _run_locked(home, max_seconds):
    """One pass of the supervisor loop; ``run`` holds learning.lock."""
    if type(max_seconds) is not int or not 1 <= max_seconds <= 86400:
        raise ValueError("Invalid learning run deadline")
    home = Path(home).resolve()
    plan = plan_at(home)
    with contextlib.nullcontext():
        state = read(home / "state.json")
        state.pop("error", None)
        deadline = time.monotonic() + max_seconds
        live = previous_bundle(home, state, plan)
        for record in state["rounds"]:
            for name in (
                "bundle",
                "report",
                "strategy_report",
                "exploration_report",
                "worker_review",
                "sealed_report",
            ):
                if not record.get(name):
                    continue
                # Only the bundle the next round starts from is read again;
                # superseded ones (62 MB each once grown) stay an archive.
                if name == "bundle" and home / record[name] != live:
                    continue
                path = (home / record[name]).resolve()
                if (
                    not path.is_relative_to(home)
                    or digest(path) != record[name + "_sha256"]
                ):
                    raise ValueError("Completed learning artifact changed")
        from .modelconfig import configuration

        # A round's checkpoints (12 bytes per parameter each, gone once it is
        # recorded) must never fill the disk; an expert's ladder trains longer.
        checkpoints = max(40, plan["steps"] * (max(STAGE_STEPS) if plan.get("subject") else 1)
                          // EVAL_EVERY + 10)
        reserve = 2 * 1024**3 + checkpoints * 12 * configuration(read(home / "config.json")).parameters()
        try:
            while len(state["rounds"]) < plan["rounds"]:
                desired = read(home / "request.json")["desired"]
                if desired == "stop" or time.monotonic() >= deadline:
                    state["phase"] = "stopped"
                    write(home / "state.json", state)
                    return state
                if desired == "pause":
                    state["phase"] = "paused"
                    write(home / "state.json", state)
                    time.sleep(0.2)
                    continue
                if shutil.disk_usage(home).free < reserve:
                    raise RuntimeError("Not enough free disk space for a learning round")
                if state.get("expert_due") and not state.get("current"):
                    try:
                        # The chosen subject stays until its round is recorded.
                        subject = state.get("expert_subject") or expert_subject(home, state)
                        state.update(phase="expert", expert_subject=subject)
                        write(home / "state.json", state)
                        finished = expert_round(
                            home, state, plan, subject, max(1, int(deadline - time.monotonic())))
                        state.pop("expert_error", None)
                    except ResourceDeferred:
                        raise
                    except Exception as exc:  # an expert never stops the core's learning
                        finished = True
                        state["expert_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                        _log("expert round failed: " + state["expert_error"])
                    if not finished:  # stop or end of the time: continued next run
                        state["phase"] = "stopped"
                        write(home / "state.json", state)
                        return state
                    state.update(expert_due=False, expert_last=state.pop("expert_subject", None),
                                 expert_turn=state.get("expert_turn", 0) + 1)
                    write(home / "state.json", state)
                if state.get("current"):
                    folder = (home / state["current"]).resolve()
                    if not folder.is_relative_to(home / "rounds"):
                        raise ValueError("Pending round path escaped learning home")
                else:
                    if plan.get("workflow_sha256"):
                        state["phase"] = "advancing_workflows"
                        write(home / "state.json", state)
                        bounded_task(
                            "workflows",
                            ["--home", home],
                            home / "workflows.log",
                            seconds=max(1, int(deadline - time.monotonic())),
                            control_home=home,
                            sandbox_ro=workflow_sockets(home, plan),
                        )
                    folder = prepare_round(home, state, plan)
                    state["current"] = str(folder.relative_to(home))
                    write(home / "state.json", state)
                metadata = read(folder / "round.json")
                if digest(folder / "data.sqlite") != metadata["data_sha256"]:
                    raise ValueError("Curriculum data changed")
                baseline = previous_bundle(home, state, plan)
                # An expert's rebuild (item 4) trains from its pinned start or
                # fresh weights (None); its review still compares with baseline.
                ladder = metadata.get("escalation") or {}
                start = baseline
                if "start" in ladder:
                    start = folder / "start.npz" if ladder["start"] else None
                    if start and digest(start) != ladder["start"]:
                        raise ValueError("Rebuild start changed")
                trained = dict(plan, steps=ladder.get("steps", plan["steps"]))
                if plan.get("strategy_mode") == "controlled":
                    from . import metastudy

                    experiment = folder / "strategies"
                    # round.json keeps the decision and begun pilots continue:
                    # a resumed round never flips. A rebuild is a new start:
                    # its pilots always run.
                    if (metadata.get("strategy_selection") != PILOTS_SKIPPED
                            and "start" not in ladder
                            and not (experiment / "plan.sha256").is_file()):
                        try:
                            reuse = pilot_reuse(home, state, plan)
                        except Exception as exc:  # never stops learning: pilots run
                            reuse = None
                            _log(f"pilot history ignored: {type(exc).__name__}: {str(exc)[:200]}")
                        if reuse:
                            metadata.update(lr=reuse["lr"], strategy_selection=PILOTS_SKIPPED,
                                            pilot_round=reuse["round"])
                            write(folder / "round.json", metadata)
                    if metadata.get("strategy_selection") != PILOTS_SKIPPED:
                        if not (experiment / "plan.sha256").is_file():
                            initialize_directory(
                                metastudy.initialize,
                                experiment,
                                home / "config.json",
                                folder / "data.sqlite",
                                initializer=start,
                                rates=PILOT_RATES,
                                steps=plan["meta_steps"],
                                device=plan["device"],
                                focus_domain=metadata.get("focus_domain"),
                                **(
                                    {"warmup": 0, "seed": procedure(plan, folder)["seed"]}
                                    if plan.get("schema", 1) >= 2
                                    else {}
                                ),
                            )

                        def notify(active):
                            state.update(
                                phase="strategy_comparison",
                                active_training=str(active.relative_to(home)),
                            )
                            write(home / "state.json", state)

                        comparison = metastudy.run(
                            experiment,
                            max_seconds=max(1, int(deadline - time.monotonic())),
                            control_home=home,
                            notify=notify,
                        )
                        if comparison["phase"] != "completed":
                            state["phase"] = comparison["phase"]
                            write(home / "state.json", state)
                            return state
                        metadata["lr"] = comparison["selected_lr"] or 0.0003
                        metadata["strategy_report_sha256"] = digest(
                            experiment / "state.json"
                        )
                        metadata["strategy_selection"] = (
                            "controlled_validation"
                            if comparison["selected_lr"]
                            else "owner_default_no_eligible_gain"
                        )
                        write(folder / "round.json", metadata)
                        start = experiment / "initial.npz"
                    if not (folder / "training/plan.sha256").is_file():
                        initialize_directory(
                            init_training,
                            folder / "training",
                            home / "config.json",
                            folder / "data.sqlite",
                            initializer=start,
                            lr=metadata["lr"],
                            focus_domain=metadata.get("focus_domain"),
                            **round_training(trained, folder),
                        )
                desired = read(home / "request.json")["desired"]
                if time.monotonic() >= deadline:
                    desired = "stop"
                train_command(folder / "training", desired)
                state["phase"] = "training"
                state["active_training"] = str((folder / "training").relative_to(home))
                write(home / "state.json", state)
                from .learningflows import profile_at

                workflow = profile_at(home, plan)
                worker_review = None
                if workflow and workflow["distributed"]:
                    from .learner_dispatch import run_round

                    result = run_round(home, folder, plan, metadata, deadline)
                    worker_review = result.get("review")
                else:
                    result = run_training(
                        folder / "training",
                        max_seconds=max(1, int(deadline - time.monotonic())),
                    )
                if result["state"] != "completed":
                    state["phase"] = result["state"]
                    write(home / "state.json", state)
                    return state
                checkpoint = result.get("checkpoint") or latest(folder / "training")[1]
                selected = None
                if not worker_review:
                    # The exactly evaluated checkpoint with the most answers
                    # (lower NLL breaks ties), not simply the last one.
                    found, selected = best_checkpoint(folder / "training")
                    checkpoint = found or checkpoint
                if time.monotonic() >= deadline:
                    raise InterruptedError(
                        "Learning time budget exhausted before review"
                    )
                state["phase"] = "reviewing"
                write(home / "state.json", state)
                # Fresh review directory makes recovery after partial postprocessing safe.
                review_dir = folder / ("review-" + uuid.uuid4().hex)
                review_dir.mkdir()
                if not worker_review:
                    # Honest confidence first (same answers): review, export
                    # and the kept candidate are the calibrated checkpoint. A
                    # worker's candidate stays as independently assessed.
                    calibrated = review_dir / "calibrated.pt"
                    bounded_task(
                        "calibrate",
                        ["--checkpoint", checkpoint, "--data", folder / "data.sqlite",
                         "--output", calibrated, "--device", plan["device"]],
                        review_dir / "calibrate.log",
                        control_home=home,
                        seconds=max(1, int(deadline - time.monotonic())),
                    )
                    checkpoint = calibrated
                report_path = review_dir / "report.json"
                args = [
                    "--checkpoint",
                    checkpoint,
                    "--data",
                    folder / "data.sqlite",
                    "--output",
                    report_path,
                ]
                if baseline:
                    args += ["--baseline", baseline]
                args += ["--limit", metadata.get("review_limit", REVIEW_LIMIT)]
                args += ["--device", plan["device"]]
                bounded_task(
                    "lesson-review",
                    args,
                    review_dir / "review.log",
                    control_home=home,
                    seconds=max(1, int(deadline - time.monotonic())),
                )
                if time.monotonic() >= deadline:
                    raise InterruptedError(
                        "Learning time budget exhausted before export"
                    )
                bundle = review_dir / "model.npz"
                bounded_task(
                    "export",
                    ["--checkpoint", checkpoint, "--output", bundle],
                    review_dir / "export.log",
                    control_home=home,
                    seconds=max(1, int(deadline - time.monotonic())),
                )
                report = read(report_path)
                accepted, acceptance = acceptance_of(report)
                exploration_path = exploration_skipped = None
                if plan.get("explore"):
                    try:
                        due = exploration_due(home, state, plan, accepted)
                    except Exception as exc:  # never stops learning: the round explores
                        due = True
                        _log(f"exploration history ignored: {type(exc).__name__}: {str(exc)[:200]}")
                    if not due:
                        exploration_skipped = "research_generation_invalid"
                if plan.get("explore") and not exploration_skipped:
                    if time.monotonic() >= deadline:
                        raise InterruptedError(
                            "Learning time budget exhausted before exploration"
                        )
                    exploration = folder / ("exploration-" + uuid.uuid4().hex)
                    args = [
                        "--bundle",
                        bundle,
                        "--data",
                        folder / "data.sqlite",
                        "--output",
                        exploration,
                        "--research-home",
                        home / "research",
                        "--topic",
                        "Research strategies for "
                        + (metadata.get("focus_domain") or "Logik"),
                        "--steps",
                        min(32, plan["meta_steps"]),  # exploration's own bound
                        "--seconds",
                        max(1, min(120, int(deadline - time.monotonic()))),
                        "--device",
                        plan["device"],
                    ]
                    if plan.get("research_reference_sha256"):
                        args += ["--reference", home / "research-reference.json"]
                    prior = next((r["exploration_report"] for r in reversed(state["rounds"])
                                  if r.get("exploration_report")), None)
                    if prior:  # gated rounds between have none
                        args += ["--prior", home / prior]
                    state["phase"] = "exploring"
                    write(home / "state.json", state)
                    bounded_task(
                        "explore",
                        args,
                        review_dir / "exploration.log",
                        seconds=max(1, int(deadline - time.monotonic())),
                        control_home=home,
                    )
                    exploration_path = exploration / "report.json"
                record = {
                    "level": metadata["level"],
                    "lr": metadata["lr"],
                    "accepted": accepted,
                    "acceptance": acceptance,
                    "selected_step": selected["step"] if selected else None,
                    "train_eval": None if worker_review else train_evaluation(folder),
                    "focus_domain": metadata.get("focus_domain"),
                    "focus_reason": metadata.get("focus_reason"),
                    "strategy_selection": metadata.get(
                        "strategy_selection", "adaptive_history"
                    ),
                    "strategy_report_sha256": metadata.get("strategy_report_sha256"),
                    "strategy_report": str(
                        (folder / "strategies/state.json").relative_to(home)
                    )
                    if metadata.get("strategy_report_sha256")
                    else None,
                    "exploration_report": str(exploration_path.relative_to(home))
                    if exploration_path
                    else None,
                    "exploration_report_sha256": digest(exploration_path)
                    if exploration_path
                    else None,
                    "candidate_sha256": report["candidate_sha256"],
                    "bundle": str(bundle.relative_to(home)),
                    "bundle_sha256": digest(bundle),
                    "report": str(report_path.relative_to(home)),
                    "report_sha256": digest(report_path),
                    "relative_nll_gain": report["nll_gain"]
                    / max(1e-12, report["baseline"]["nll"]),
                    "worker_review": worker_review,
                    "worker_review_sha256": digest(home / worker_review)
                    if worker_review
                    else None,
                }
                if exploration_skipped:
                    record["exploration_skipped"] = exploration_skipped
                if ladder:
                    record["escalation"] = ladder
                gate = review_gate(report, GATE_DOMAINS, GATE_MIN_EXAMPLES)
                record["gate"] = gate["passed"]
                if gate["passed"] and accepted:
                    # Confirmed on the sealed split, never used for selection.
                    state["phase"] = "confirming"
                    write(home / "state.json", state)
                    sealed = review_dir / "sealed.json"
                    bounded_task(
                        "evaluate",
                        [
                            "--checkpoint",
                            checkpoint,
                            "--data",
                            folder / "data.sqlite",
                            "--split",
                            "sealed",
                            "--balanced",
                            "--limit",
                            metadata.get("review_limit", REVIEW_LIMIT),
                            "--device",
                            plan["device"],
                            "--output",
                            sealed,
                        ],
                        review_dir / "sealed.log",
                        control_home=home,
                        seconds=max(1, int(deadline - time.monotonic())),
                    )
                    confirmation = review_gate(
                        {"strata": {"validation": read(sealed)["strata"]}},
                        GATE_DOMAINS,
                        GATE_MIN_EXAMPLES,
                    )
                    record.update(
                        sealed_report=str(sealed.relative_to(home)),
                        sealed_report_sha256=digest(sealed),
                        sealed_gate=confirmation["passed"],
                    )
                mastered = report.get("planning")
                if accepted and mastered and mastered["candidate"] == mastered["examples"]:
                    state["phase"] = "confirming"
                    write(home / "state.json", state)
                    try:
                        record["planning_mastery"] = planning_stage(
                            home, state, report, checkpoint, folder / "data.sqlite", review_dir,
                            deadline, plan["device"])
                    except (InterruptedError, ResourceDeferred):
                        raise
                    except Exception as exc:  # the check never costs the accepted round
                        record["planning_mastery"] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
                        _log("planning check failed: " + record["planning_mastery"]["error"])
                if not accepted and report.get("planning"):
                    try:
                        if practice_due(home, state["rounds"] + [record], plan):
                            record["planning_practice_reroll"] = state.get("planning_practice", 0) + 1
                    except Exception as exc:  # the check never costs the round
                        _log(f"planning practice check failed: {type(exc).__name__}: {str(exc)[:200]}")
                remember(home, record, report)
                state["rounds"].append(record)
                if record.get("sealed_gate"):
                    state["level"] = min(plan["max_level"], state["level"] + 1)
                outcome = (record.get("planning_mastery") or {}).get("outcome")
                if outcome == "harder":  # harder chains replace the practice of the stage before
                    state.update(planning_stage=state.get("planning_stage", 0) + 1,
                                 planning_practice=0)
                elif outcome == "practice":
                    state["planning_practice"] = state.get("planning_practice", 0) + 1
                if record.get("planning_practice_reroll"):
                    state["planning_practice"] = record["planning_practice_reroll"]
                state.update(current=None, phase="ready")
                state.pop("active_training", None)
                if plan.get("experts"):
                    state["expert_due"] = True  # next: one round of a subject expert
                write(home / "state.json", state)
                prune(folder, keep=checkpoint if accepted else None)
                if accepted and baseline and baseline.is_relative_to(home / "rounds"):
                    prune(baseline.parent.parent)  # its kept checkpoint is superseded
                thin(home, state, plan)
                observe_topics(home, record, report)
            if plan.get("workflow_sha256"):
                state["phase"] = "advancing_workflows"
                write(home / "state.json", state)
                bounded_task(
                    "workflows",
                    ["--home", home],
                    home / "workflows.log",
                    seconds=max(1, int(deadline - time.monotonic())),
                    control_home=home,
                    sandbox_ro=workflow_sockets(home, plan),
                )
            state["phase"] = "budget_complete"
            write(home / "state.json", state)
            return state
        except InterruptedError as exc:
            state["phase"] = "stopped"
            state["stop_reason"] = str(exc)[:600]
            write(home / "state.json", state)
            return state
        except ResourceDeferred:
            # Not an error: run() waits for free RAM and continues this round.
            state["phase"] = "waiting_for_memory"
            write(home / "state.json", state)
            raise
        except Exception as exc:
            state.update(phase="error", error=str(exc))
            write(home / "state.json", state)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init")
    p.add_argument("--home", required=True)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--steps", type=int, default=ROUND_STEPS)
    p.add_argument("--max-level", type=int, default=8)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--config")
    p.add_argument(
        "--strategy-mode", choices=("controlled", "adaptive"), default="controlled"
    )
    p.add_argument("--meta-steps", type=int, default=PILOT_STEPS)
    p.add_argument("--explore", action="store_true")
    p.add_argument("--research-reference")
    p.add_argument("--initializer")
    p.add_argument("--workflow")
    p.add_argument("--batch", type=int)
    p = sub.add_parser("extend")
    p.add_argument("--home", required=True)
    p.add_argument("--rounds", type=int, required=True)
    p = sub.add_parser("upgrade")
    p.add_argument("--home", required=True)
    p.add_argument("--start", choices=("auto", *STARTS), default="auto")
    p.add_argument("--steps", type=int, default=ROUND_STEPS)
    p.add_argument("--batch", type=int)
    p.add_argument("--max-seconds", type=int, default=86400)
    p = sub.add_parser("experts")
    p.add_argument("--home", required=True)
    p = sub.add_parser("verbund")
    p.add_argument("--home", required=True)
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p = sub.add_parser("chat")
    p.add_argument("--home", required=True)
    p.add_argument("--state", required=True, dest="state_dir",
                   help="UGIN's state folder (registry and the old chat model)")
    p = sub.add_parser("grow")
    p.add_argument("--home", required=True)
    p.add_argument("--layers", type=int, required=True)
    p.add_argument("--width", type=int, required=True)
    for name in ("run", "start", "pause", "resume", "stop", "status"):
        p = sub.add_parser(name)
        p.add_argument("--home", required=True)
        if name in ("run", "start"):
            p.add_argument("--max-seconds", type=int, default=86400)
    args = vars(parser.parse_args())
    operation = args.pop("command")
    home = Path(args["home"]).resolve()
    if operation == "init":
        result = initialize(**args)
    elif operation == "extend":
        result = extend(**args)
    elif operation == "upgrade":
        result = upgrade(**args)
    elif operation == "grow":
        result = grow(**args)
    elif operation == "chat":
        result = takeover(**args)
    elif operation == "experts":
        result = experts(**args)
    elif operation == "verbund":
        from .verbund import check

        result = check(**args)
    elif operation == "run":
        result = run(**args)
    elif operation == "start":
        command(home, "run")
        with (home / "supervisor.log").open("ab") as log:
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "ugin.learningplan",
                    "run",
                    "--home",
                    str(home),
                    "--max-seconds",
                    str(args["max_seconds"]),
                ],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        result = {"starting_pid": child.pid}
    elif operation == "status":
        result = read(home / "state.json")
        if result.get("current"):
            path = (
                home
                / result.get(
                    "active_training", str(home / result["current"] / "training")
                )
            ).resolve()
            if not path.is_relative_to(home / result["current"]):
                raise ValueError("Active trainer escaped its round")
            path = path / "state.json"
            if path.is_file():
                result["training"] = read(path)
    else:
        command(home, {"pause": "pause", "resume": "run", "stop": "stop"}[operation])
        result = {"requested": operation}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Closed, measured self-improvement cycle for UGIN's own learning procedure.

One cycle: train the current champion procedure (reference) -> diagnose a
weakness from measurements -> derive bounded hypotheses -> train each
experimental procedure in an isolated, resource-limited child process with
identical seeds/data/steps -> select on validation -> compare against the
unchanged reference on sealed task families never used for training or
selection -> provisional acceptance -> confirmation with fresh seeds ->
final acceptance or automatic rollback.

What can change: training procedure (learning rate, warmup, batch, curriculum
focus, fewer steps than the budget) and model width, depth and expansion
inside fixed bounds. What cannot change: the training/evaluation code, the
dataset, the step budget (a maximum), security modules, permissions and
resource limits. All results, including refuted hypotheses, are stored and
steer later cycles. Nothing here is simulated: every number comes from a real
training run and a real evaluation.

Decision 15 (efficiency): a change never costs more compute than the champion
(training FLOPs and parameters, measured deterministically on this PC). It is
accepted either for quality (clearly better) or for efficiency (clearly
cheaper at nearly the same quality, never drifting from the last quality
level); both kinds of hypotheses are tried in every cycle.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import re
import stat
import time
from pathlib import Path
from typing import Any

from .common import atomic_write, canonical
from .resourceguard import ResourceDeferred, estimate_training_bytes, smaller_microbatch

DEFAULT_PROCEDURE: dict[str, dict[str, Any]] = {
    "model": {
        "width": 64,
        "layers": 2,
        "heads": 4,
        "context": 256,
        "expansion": 2,
        "checkpoint_blocks": False,
    },
    "training": {
        "lr": 0.0003,
        "warmup": 50,
        "batch": 4,
        "accumulate": 1,
        "focus_domain": None,
    },
}
BOUNDS = {"lr": (1e-5, 3e-3), "warmup": (0, 400), "width": (32, 128), "layers": (1, 4),
          "expansion": (1, 4), "batch": (1, 8), "accumulate": (1, 4)}
# Acceptance rules are fixed by the owner-side code, not by hypotheses.
MIN_RELATIVE_GAIN = 0.02
MAX_DOMAIN_REGRESSION = 0.05
# Decision 15: an efficiency step saves at least this much training compute
# and loses at most this much NLL against the reference and against the last
# quality acceptance (the quality anchor), so losses never add up.
MIN_RELATIVE_COST_SAVING = 0.10
EFFICIENCY_NLL_TOLERANCE = 0.01
EFFICIENCY_KINDS = ("width_down", "width_down_lr", "expansion_down", "depth_down",
                    "steps_down", "batch_down", "combine_cost")
# Hypotheses per cycle; half the slots are reserved for each objective.
HYPOTHESES_PER_CYCLE = 6
EVAL_LIMIT = 256
# Fresh audit tasks per cycle: families never trained and never audited before.
AUDIT_FAMILIES = 120
# Decision 14: local runs checkpoint this often, so a pause, a RAM limit or an
# interruption costs at most this much training; the run continues from there.
CHECKPOINT_SECONDS = 300
# Memory deferrals tolerated at one row per micro-batch before a run is
# recorded as resource-limited (never as refuted).
MAX_DEFERRALS_AT_ONE_ROW = 3
# Files in a seed folder may come from the sandboxed child (it can write the
# folder): read with O_NOFOLLOW and at most this many bytes.
MAX_UNTRUSTED_BYTES = 16 * 1024**2


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    atomic_write(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def procedure_id(procedure):
    return hashlib.sha256(canonical(procedure)).hexdigest()[:16]


def validate_procedure(procedure, steps=None):
    """Owner bounds. ``steps`` is the step budget of the home: a procedure may
    train fewer steps (``training.steps``, at least a quarter), never more;
    without the budget such a procedure is refused."""
    from .modelconfig import configuration

    if set(procedure) != {"model", "training"}:
        raise ValueError("Procedure needs exactly model and training")
    t, m = procedure["training"], procedure["model"]
    if set(m) != set(DEFAULT_PROCEDURE["model"]):
        raise ValueError("Unexpected model fields")
    configuration(m)  # also: head width even and dividing the width
    if set(t) - {"steps"} != set(DEFAULT_PROCEDURE["training"]):
        raise ValueError("Unexpected training fields")
    if not (BOUNDS["lr"][0] <= t["lr"] <= BOUNDS["lr"][1]) or not math.isfinite(t["lr"]):
        raise ValueError("Learning rate outside owner bounds")
    for key, value in (("warmup", t["warmup"]), ("width", m["width"]), ("layers", m["layers"]),
                       ("expansion", m["expansion"]), ("batch", t["batch"]),
                       ("accumulate", t["accumulate"])):
        if type(value) is not int or not BOUNDS[key][0] <= value <= BOUNDS[key][1]:
            raise ValueError(f"{key} outside owner bounds")
    # Fixed: the data was prepared for this context; block checkpointing only
    # adds compute.
    if m["context"] != DEFAULT_PROCEDURE["model"]["context"] or m["checkpoint_blocks"]:
        raise ValueError("Context and block checkpointing are fixed")
    if "steps" in t and (steps is None or type(t["steps"]) is not int
                         or not steps // 4 <= t["steps"] <= steps):
        raise ValueError("Step count outside the owner's step budget")
    if t["focus_domain"] is not None and not isinstance(t["focus_domain"], str):
        raise ValueError("Invalid focus domain")
    return procedure


def _steps(procedure, settings):
    """Training steps of a procedure: its own (fewer) or the home's budget."""
    return procedure["training"].get("steps", settings["steps"])


# --------------------------------------------------------------------- state


def initialize(home, level=2, steps=200, seeds=(1, 2, 3), confirm_seeds=(11, 12, 13)):
    """Create a self-improvement home with a fixed dataset and budget."""
    from .modeldata import prepare
    from .studydata import rows

    home = Path(home)
    if (home / "settings.json").exists():
        raise ValueError("Self-improvement home already initialized")
    home.mkdir(parents=True, exist_ok=True)
    for name in ("versions", "cycles"):
        (home / name).mkdir(exist_ok=True)
    source = home / "curriculum.jsonl"
    source.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows(level))
    )
    counts = prepare(source, home / "data.sqlite", DEFAULT_PROCEDURE["model"]["context"])
    write(
        home / "settings.json",
        {
            "level": level,
            "steps": steps,
            "seeds": list(seeds),
            "confirm_seeds": list(confirm_seeds),
            "data_sha256": digest(home / "data.sqlite"),
            "splits": counts,
            "created": time.time(),
        },
    )
    version = {
        "version": 0,
        "procedure": validate_procedure(copy.deepcopy(DEFAULT_PROCEDURE)),
        "parent": None,
        "status": "accepted",
        "origin": "initial owner default",
    }
    write(home / "versions" / "v0000.json", version)
    write(home / "champion.json", {"version": 0})
    write(home / "request.json", {"desired": "run"})
    return status(home)


def champion(home):
    home = Path(home)
    pointer = read(home / "champion.json")
    return read(home / "versions" / f"v{pointer['version']:04d}.json")


def _set_champion(home, version):
    write(Path(home) / "champion.json", {"version": version})


def ancestors(home, version):
    """Procedures of all accepted predecessors of a version."""
    result = []
    while version["parent"] is not None:
        version = read(Path(home) / "versions" / f"v{version['parent']:04d}.json")
        result.append(version["procedure"])
    return result


def knowledge(home):
    path = Path(home) / "knowledge.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _learn(home, record):
    with (Path(home) / "knowledge.jsonl").open("a") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def command(home, desired):
    if desired not in ("run", "pause", "stop"):
        raise ValueError("run/pause/stop only")
    write(Path(home) / "request.json", {"desired": desired})


def recover(home):
    """After a crash a provisional champion is never kept: roll back."""
    current = champion(home)
    if current["status"] == "provisional":
        rollback(home, reason="crash or stop before confirmation")
        return True
    return False


def rollback(home, reason="owner request"):
    home = Path(home)
    current = champion(home)
    if current["parent"] is None:
        raise ValueError("Initial procedure has no parent")
    current["status"] = "rolled_back"
    current["rollback_reason"] = reason
    current["rolled_back_at"] = time.time()
    write(home / "versions" / f"v{current['version']:04d}.json", current)
    _set_champion(home, current["parent"])
    _learn(
        home,
        {
            "event": "rollback",
            "version": current["version"],
            "to": current["parent"],
            "reason": reason,
            "hypothesis": current.get("hypothesis"),
            "at": time.time(),
        },
    )
    return champion(home)


def _version_files(home):
    """Version records only (vNNNN.json), not their evidence seals."""
    return sorted(p for p in (Path(home) / "versions").glob("v*.json")
                  if re.fullmatch(r"v\d{4}", p.stem))


def _next_version(home):
    return max(int(p.stem[1:]) for p in _version_files(home)) + 1


def status(home):
    home = Path(home)
    current = champion(home)
    versions = _version_files(home)
    records = len(knowledge(home))
    cost = procedure_cost(home, current["procedure"])
    base = procedure_cost(home, read(home / "versions" / "v0000.json")["procedure"])
    spent = read(home / "exhausted.json") if (home / "exhausted.json").exists() else {}
    last = None
    for path in sorted(home.glob("cycles/c[0-9][0-9][0-9][0-9]/cycle.json"), reverse=True):
        log = read(path)
        if "decision" in log:
            last = {"cycle": log["cycle"], "finished": log.get("finished")} | {
                k: log["decision"].get(k) for k in ("selected", "objective", "accepted", "version")}
            break
    return {
        "champion": current["version"],
        "champion_status": current["status"],
        "procedure": current["procedure"],
        "procedure_id": procedure_id(current["procedure"]),
        # How the champion got in (versions before decision 15: quality).
        "objective": current.get("objective"),
        "cost": cost,
        "cost_relative_to_v0": {k: cost[k] / base[k] for k in ("parameters", "train_flops")
                                if cost[k] and base[k]},
        "last_decision": last,
        "exhausted": spent.get("version") == current["version"]
        and spent.get("knowledge_records") == records,
        "versions": [
            {k: read(v).get(k) for k in ("version", "status", "parent", "hypothesis")}
            for v in versions
        ],
        "knowledge_records": records,
        "request": read(home / "request.json")["desired"],
        "cycle_running": cycle_running(home),
    }


# ------------------------------------------------------------------ measuring


class Stopped(Exception):
    """Owner stop or exhausted owner budget; partial results stay on disk."""


class ResourceLimited(Stopped):
    """A RAM limit paused a run (decision 14): no result is cached, nothing is
    refuted; the cycle resumes later from the run's newest checkpoint."""

    def __init__(self, message, reason="memory_oom"):
        super().__init__(message)
        self.reason = reason


def _resource_failure(record):
    """Failures that were only RAM limits (also records from before decision
    14, when they were cached as ordinary failures)."""
    if record.get("resource_limited"):
        return True
    failures = record.get("failures") or (
        [record["failed"]] if isinstance(record.get("failed"), str) else []
    )
    return bool(failures) and all(
        str(f).startswith(("MemoryError", "ResourceDeferred", "resource_limited"))
        for f in failures
    )


def _bounded(home, operation, args, log, seconds, writable):
    """Resource-bounded child in a bubblewrap sandbox: no network, read-only
    host with private /tmp, /run and /dev; the self-improvement folder is
    readable, only ``writable`` (the run's own folder) can be changed.

    A trainer with a control dir (inside ``writable``) is stopped
    cooperatively at the soft RAM limit (not twice in a row); its start waits
    for free RAM."""
    from .learningplan import bounded_task

    words = [str(a) for a in args]
    extra: dict[str, Any] = {}
    if operation == "train" and "--control-dir" in words:
        extra["trainer_control"] = Path(words[words.index("--control-dir") + 1])
        # The soft stop is a one-time early warning, never a standing ceiling:
        # right after a soft deferral only the hard limit stays armed.
        last = _load_untrusted(Path(writable) / "resource.json") or {}
        extra["soft_limit"] = last.get("last_reason") != "memory_soft"
    if operation == "train" and "--config" in words:
        from .modeltypes import configuration

        rows = words[words.index("--microbatch" if "--microbatch" in words else "--batch") + 1]
        extra["need_bytes"] = estimate_training_bytes(
            configuration(read(words[words.index("--config") + 1])), int(rows)
        )
    return bounded_task(
        operation,
        args,
        log,
        seconds=seconds,
        control_home=home,
        sandbox_rw=[Path(writable).resolve()],
        sandbox_ro=[Path(home).resolve()],
        **extra,
    )


def _regular(path, directory=False):
    """True if ``path`` is a real file (or directory). A seed folder is
    writable by the sandboxed child, so anything else found there (a symlink,
    FIFO, device or the wrong kind) is removed or moved aside, never followed.
    Only called while no child of this folder runs."""
    try:
        mode = os.lstat(path).st_mode
    except (FileNotFoundError, NotADirectoryError):
        return False
    if stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode):
        return True
    path = Path(path)
    if stat.S_ISDIR(mode):
        path.rename(path.with_name(f"rejected-{time.time_ns()}"))
    else:
        path.unlink()  # removes a symlink itself, not its target
    return False


def _read_untrusted(path, limit=MAX_UNTRUSTED_BYTES):
    """Text of a regular file in a sandbox-writable folder: no symlink is
    followed, no FIFO or device is read, at most ``limit`` bytes."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Not a regular file: {path}")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"File too large: {path}")
    return data.decode(errors="replace")


def _tail(path, size=600):
    """The end of a child's log without following a link it planted."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError:
        return ""
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return ""
        stream.seek(max(0, info.st_size - 4 * size))
        return stream.read(4 * size).decode(errors="replace")[-size:]


def _read_json(path):
    return json.loads(_read_untrusted(path))


def _load_untrusted(path):
    """A JSON object from a sandbox-writable folder, or None."""
    if not _regular(path):
        return None
    try:
        value = _read_json(path)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _interrupt(folder, run, earlier, stick):
    """Keep an unfinished run aside, with the curve prefix it continued and
    its stick provenance, so a later attempt can resume from it."""
    if not _regular(run, directory=True):
        return  # a planted link or file is gone; nothing to resume
    target = folder / f"interrupted-{time.time_ns()}"
    run.rename(target)
    for source, name in ((earlier, "prefix.jsonl"), (stick, "stick.json")):
        if _regular(source):
            # The new name inside a fresh rename target is written with
            # mkstemp + replace, so no link the child left can redirect it.
            atomic_write(target / name, _read_untrusted(source).encode())


def _resume_point(folder, steps):
    """(step, checkpoint, curve 1..step, run) of the newest checkpoint of an
    interrupted local run whose curve is complete up to it, or None."""
    best = None
    for old in folder.glob("interrupted-*"):
        if not _regular(old, directory=True):
            continue
        lines = []
        for name in ("prefix.jsonl", "metrics.jsonl"):
            if _regular(old / name):
                try:
                    lines += _read_untrusted(old / name).splitlines()
                except (OSError, ValueError):
                    break
        metrics = []
        for line in lines:  # a torn last line ends the usable curve
            try:
                metrics.append(json.loads(line))
            except ValueError:
                break
        for path in old.glob("step-*.pt"):
            match = re.fullmatch(r"step-([0-9]{9})\.pt", path.name)
            k = int(match[1]) if match else 0
            if not 0 < k < steps or (best and k <= best[0]) or not _regular(path):
                continue
            try:
                _stick_curve(metrics[:k], k)  # same rule as for stick curves
            except (ValueError, TypeError, AttributeError):
                continue
            best = (k, path, metrics[:k], old)
    return best


def fresh_audit(home, number):
    """Per-cycle audit set from families that were never trained.

    Families no earlier cycle audited come first; once those run out,
    earlier audit families fill up the set (still never trained). Returns
    None when no untrained family is left at all. The counts are kept in
    ``audit-info.json`` of the cycle."""
    import sqlite3

    from .modeldata import prepare, split_for
    from .studydata import rows

    home = Path(home)
    folder = home / "cycles" / f"c{number:04d}"
    path = folder / "audit.sqlite"
    if path.exists():
        return path
    info_path = folder / "audit-info.json"
    if info_path.exists() and "unavailable" in read(info_path):
        return None
    settings = read(home / "settings.json")
    with sqlite3.connect((home / "data.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        known = {row[0] for row in db.execute("SELECT family FROM samples")}
    used_path = home / "audit-families.json"
    used = set(read(used_path)) if used_path.exists() else set()
    context = DEFAULT_PROCEDURE["model"]["context"]
    # prepare() needs every split; one untrained family each fills train and
    # validation. Only the sealed part is evaluated and lineage-checked.
    candidates: dict[str, list] = {}
    # The curriculum ends at level 8 (studydata refuses higher levels).
    for level in range(settings["level"] + 1, min(settings["level"] + 9, 9)):
        for row in rows(level):
            family = row["family"]
            if family in known or len((row["question"] + row["answer"]).encode()) > context - 64:
                continue
            if row not in candidates.setdefault(family, []):
                candidates[family].append(row)
    ordered = sorted(candidates, key=lambda f: f in used)  # never-audited first, stable
    sealed = [f for f in ordered if split_for(f) == "sealed"][:AUDIT_FAMILIES]
    filler = [next(f for f in ordered if split_for(f) == b)
              for b in ("train", "validation") if any(split_for(f) == b for f in ordered)]
    info = {"families": len(sealed), "new": sum(f not in used for f in sealed),
            "reused": sum(f in used for f in sealed)}
    folder.mkdir(parents=True, exist_ok=True)
    if not sealed or len(filler) < 2:
        write(info_path, info | {"unavailable": "no untrained families left"})
        return None
    groups = {f: candidates[f] for f in filler + sealed}
    source = folder / "audit.jsonl"
    source.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n" for f in groups for r in groups[f]
        )
    )
    prepare(source, path, context)
    write(used_path, sorted(used | set(groups)))
    write(info_path, info)  # only once the set exists: an interruption rebuilds it
    return path


def _sampler(home, procedure, seed):
    """What decides the training rows of a run: data, steps, batch shape,
    seed and focus (not the model, not the learning rate)."""
    settings = read(Path(home) / "settings.json")
    t = procedure["training"]
    return {"data_sha256": settings["data_sha256"], "steps": _steps(procedure, settings),
            "batch": t["batch"], "accumulate": t["accumulate"], "seed": seed,
            "focus_domain": t["focus_domain"]}


def _cost(procedure, tokens):
    """Cost of one run from its replayed token counts (``tokens`` holds the
    sampler and the counts). Wall time is never part of it."""
    from .modelconfig import configuration, flops_per_token, train_flops

    config = configuration(procedure["model"])
    rows = tokens["steps"] * tokens["batch"] * tokens["accumulate"]
    return {
        "parameters": config.parameters(),
        "inference_flops_per_token": flops_per_token(config, config.context),
        "steps": tokens["steps"],
        "train_tokens": tokens["tokens"],
        "train_target_tokens": tokens["target_tokens"],
        "train_flops": train_flops(config, tokens["tokens"], rows),
    }


def _tokens_path(home, sampler):
    return Path(home) / "costs" / f"{hashlib.sha256(canonical(sampler)).hexdigest()[:16]}.json"


def run_cost(home, procedure, seed, deadline):
    """Decision 15: deterministic cost of (procedure, seed), measured only on
    this PC. The token counts come from replaying the run's sampler (no model)
    in the sandboxed, resource-bounded child, once per sampler; a stick's
    metrics are never a cost source."""
    from .learningplan import bounded_task

    home = Path(home)
    sampler = _sampler(home, procedure, seed)
    path = _tokens_path(home, sampler)
    if path.exists():
        return _cost(procedure, read(path))
    work = path.with_suffix("")
    work.mkdir(parents=True, exist_ok=True)
    log = work / "count.log"
    if log.is_symlink() or log.exists():
        log.unlink()  # the child can write here: a fresh, regular log only
    args = ["--data", home / "data.sqlite", "--context", procedure["model"]["context"],
            "--steps", sampler["steps"], "--batch", sampler["batch"],
            "--accumulate", sampler["accumulate"], "--seed", seed]
    if sampler["focus_domain"]:
        args += ["--focus-domain", sampler["focus_domain"]]
    bounded_task("count-tokens", args, log, seconds=max(30, int(deadline - time.monotonic())),
                 control_home=home, sandbox_rw=[work.resolve()], sandbox_ro=[home.resolve()])
    lines = [x for x in _read_untrusted(log).splitlines() if x.startswith("{")]
    value = json.loads(lines[-1]) if lines else {}
    if value.get("steps") != sampler["steps"] or any(
        type(value.get(k)) is not int or value[k] < 0 for k in ("tokens", "target_tokens")
    ):
        raise ValueError("Sampler replay gave no valid token count")
    tokens = sampler | {"tokens": value["tokens"], "target_tokens": value["target_tokens"]}
    write(path, tokens)
    return _cost(procedure, tokens)


def summarize_cost(results):
    """Mean cost over seeds, or None if any run has no measured cost."""
    costs = [r.get("cost") for r in results]
    if not costs or any(c is None for c in costs):
        return None
    return {k: mean([c[k] for c in costs]) for k in costs[0]}


def procedure_cost(home, procedure):
    """Cost of a procedure over the selection seeds from measured replays
    only (for status); training figures are None until measured."""
    from .modelconfig import configuration, flops_per_token

    config = configuration(procedure["model"])
    value = {"parameters": config.parameters(),
             "inference_flops_per_token": flops_per_token(config, config.context),
             "train_flops": None}
    settings = Path(home) / "settings.json"
    paths = [_tokens_path(home, _sampler(home, procedure, s))
             for s in (read(settings)["seeds"] if settings.exists() else ())]
    if paths and all(p.exists() for p in paths):
        value["train_flops"] = mean([_cost(procedure, read(p))["train_flops"] for p in paths])
    return value


def _job(home, procedure, seed):
    """The exact training a stick runs for (procedure, seed)."""
    t = procedure["training"]
    return {
        "data": Path(home) / "data.sqlite", "config": procedure["model"],
        "steps": _steps(procedure, read(Path(home) / "settings.json")),
        "batch": t["batch"], "accumulate": t["accumulate"],
        "settings": {"lr": t["lr"], "seed": seed, "warmup": t["warmup"],
                     "precision": "float32", "focus_domain": t["focus_domain"]},
    }


def _offer(pool, home, runs):
    """Offer all but the first run (the main PC starts that one at once)."""
    if pool is None:
        return
    for folder, procedure, seed in reversed(runs[1:]):
        try:
            pool.offer(folder, **_job(home, procedure, seed))
        except Exception as error:  # offering is optional: trained here instead
            Path(folder).mkdir(parents=True, exist_ok=True)
            write(Path(folder) / "offer-failed.json", {"error": str(error)[:300]})


def train_and_evaluate(home, folder, procedure, seed, splits, deadline, audit=None,
                       pool=None):
    """Isolated training + evaluation; cached on disk so restarts reuse results.

    The pseudo split "audit" evaluates the fresh per-cycle audit set ``audit``
    (lineage-checked: none of its families may have been trained). With a
    stick ``pool`` the training may come from a USB-stick worker (or continue
    from its last upload); evaluation always runs here.
    """
    home, folder = Path(home), Path(folder)
    settings = read(home / "settings.json")
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / "result.json"
    previous: dict[str, Any] = {}
    if _regular(result_path):
        cached = _read_json(result_path)
        if _resource_failure(cached) and not cached.get("resource_limited"):
            # Cached before decision 14: a RAM abort is retried, not reused.
            result_path.rename(folder / f"resource-failed-{time.time_ns()}.json")
        elif cached.get("resource_limited") or all(
            s in cached["evaluations"] for s in splits
        ):
            return _with_cost(home, folder, procedure, seed, deadline, cached)
        else:
            previous = cached  # more splits for a trained run: keep its facts
    config = folder / "model.json"
    write(config, procedure["model"])
    run = folder / "run"
    log = folder / "train.log"
    t = procedure["training"]
    steps = _steps(procedure, settings)
    started = time.monotonic()
    trained = False
    checkpoint = run / f"step-{steps:09d}.pt"
    result = {"seed": seed, "procedure_id": procedure_id(procedure), "evaluations": {}}
    earlier = folder / "stick-metrics.jsonl"
    stick = folder / "stick.json"
    resource_path = folder / "resource.json"
    resources = _load_untrusted(resource_path) or {}
    deferrals, at_one_row = (
        n if type(n) is int and 0 <= n <= 10**6 else 0
        for n in (resources.get("train_memory_deferrals"), resources.get("at_one_row"))
    )
    microbatch = smaller_microbatch(t["batch"], deferrals)
    phase = "prepare"
    try:
        remote = None
        # The child can write this folder: drop planted links before any use.
        for path in (log, folder / "eval.log", earlier, stick):
            _regular(path)
        if _regular(run, directory=True) and _regular(checkpoint) and not _regular(
            run / "metrics.jsonl"
        ):
            _interrupt(folder, run, earlier, stick)  # incomplete copy
        if not checkpoint.exists():
            if _regular(run, directory=True):
                # An interrupted run directory is preserved, never overwritten.
                _interrupt(folder, run, earlier, stick)
            if pool is not None:
                remote = pool.collect(folder, lambda: _check(home, deadline))
        if remote:
            write(stick, {"worker": remote["worker"], "job": remote["job"],
                          "resumed_at_step": remote.get("step")})
        if remote and "result" in remote:
            trained = True
            _stick_curve(remote["metrics"], steps)
            # Staged, then renamed: the run directory only ever appears complete.
            staging = folder / f"stick-run-{time.time_ns()}"
            staging.mkdir()
            (staging / "metrics.jsonl").write_text(
                "".join(json.dumps(m) + "\n" for m in remote["metrics"]))
            os.replace(remote["result"], staging / checkpoint.name)
            staging.rename(run)
        elif not checkpoint.exists():
            args = [
                "--data", home / "data.sqlite", "--config", config, "--output", run,
                "--steps", steps, "--batch", t["batch"], "--accumulate", t["accumulate"],
                "--lr", t["lr"], "--warmup", t["warmup"], "--seed", seed,
                "--eval-every", steps, "--eval-limit", 64,
            ]
            if t["focus_domain"]:
                args += ["--focus-domain", t["focus_domain"]]
            # Time checkpoints (no validation, so the curve is unchanged) and a
            # control file in the run's own writable folder: a soft RAM limit
            # or an owner stop then saves the run, and a later attempt resumes.
            args += ["--control-dir", folder, "--checkpoint-seconds", CHECKPOINT_SECONDS]
            if microbatch:
                args += ["--microbatch", microbatch]
            local = None if remote else _resume_point(folder, steps)
            if remote:
                # Continue exactly from the stick's last streamed checkpoint.
                _stick_curve(remote["metrics"], remote["step"])
                args += ["--resume", remote["resume"]]
                atomic_write(earlier, "".join(
                    json.dumps(m) + "\n" for m in remote["metrics"]).encode())
            elif local:
                # Continue an interrupted local run (exact resume: weights,
                # optimizer, sampler and RNG state) instead of starting over.
                step, path, lines, source = local
                args += ["--resume", path]
                atomic_write(earlier, "".join(json.dumps(m) + "\n" for m in lines).encode())
                if _regular(source / "stick.json"):  # the curve began on a stick
                    atomic_write(stick, _read_untrusted(source / "stick.json").encode())
                else:
                    stick.unlink(missing_ok=True)
                result["resumed_at_step"] = step
            else:
                earlier.unlink(missing_ok=True)
                stick.unlink(missing_ok=True)
            write(folder / "control.json", {"desired": "run"})
            phase = "train"
            trained = True
            try:
                _bounded(
                    home, "train", args, log, max(30, int(deadline - time.monotonic())),
                    folder,
                )
            finally:
                # No result and no evaluation exists for an unfinished run, so
                # any found now were written by the child: never trust them.
                for forged in (result_path, *folder.glob("eval-*.json")):
                    forged.unlink(missing_ok=True)
            if microbatch:
                result["microbatch"] = microbatch
        # Wall time is informational only (heat, quota and owner pauses are
        # in it); a later call that only adds evaluations keeps the old value.
        for key in ("train_seconds", "microbatch", "resumed_at_step"):
            if key in previous and key not in result:
                result[key] = previous[key]
        if trained:
            result["train_seconds"] = time.monotonic() - started
        result["checkpoint"] = str(checkpoint.relative_to(home))
        if not (
            _regular(run, directory=True)
            and _regular(checkpoint)
            and _regular(run / "metrics.jsonl")
        ):
            raise ValueError("Training left no final checkpoint and curve")
        result["checkpoint_sha256"] = digest(checkpoint)
        if _regular(stick):
            result["stick"] = _read_json(stick)
        lines = _read_untrusted(run / "metrics.jsonl").splitlines()
        if _regular(earlier):  # steps the stick trained before the takeover
            lines = _read_untrusted(earlier).splitlines() + lines
        metrics = [json.loads(x) for x in lines]
        if not metrics:
            raise ValueError("Training wrote no curve")
        result["curve"] = [m["train_nll"] for m in metrics]
        result["clipped_fraction"] = sum(m["gradient_norm"] > 1.0 for m in metrics) / len(metrics)
        phase = "cost"
        try:
            result["cost"] = run_cost(home, procedure, seed, deadline)
        except (ResourceDeferred, InterruptedError):
            raise
        except (RuntimeError, ValueError, OSError) as error:
            # No cost: this run can then pass no cost-aware comparison.
            result["cost_error"] = f"{type(error).__name__}: {str(error)[:200]}"
        logged = [m.get("tokens") for m in metrics]
        if ("cost" in result and not _regular(stick)
                and all(type(n) is int for n in logged)
                and sum(logged) != result["cost"]["train_tokens"]):
            raise ValueError("Logged training tokens differ from the sampler replay")
        phase = "evaluate"
        for split in splits:
            output = folder / f"eval-{split}.json"
            if not _regular(output):
                source = ["--data", home / "data.sqlite", "--split", split]
                if split == "audit":
                    source = ["--data", audit, "--split", "sealed", "--audit"]
                _bounded(
                    home,
                    "evaluate",
                    ["--checkpoint", checkpoint, *source, "--limit", EVAL_LIMIT,
                     "--output", output],
                    folder / "eval.log",
                    max(30, int(deadline - time.monotonic())),
                    folder,
                )
            report = _read_json(output)
            result["evaluations"][split] = {
                "nll": report["nll"],
                "exact": report["exact"],
                "examples": report["examples"],
                "domains": {
                    k: {"nll": v["nll"], "exact": v["exact"], "examples": v["examples"]}
                    for k, v in report["domains"].items()
                },
            }
        if _regular(stick) and not _read_json(stick).get("verified"):
            # The stick's work trained and evaluated fine here once; later
            # failures (e.g. an added split) are ordinary run failures.
            write(stick, _read_json(stick) | {"verified": True})
            result["stick"] = read(stick)
    except InterruptedError as error:
        # Owner stop or exhausted budget: nothing is cached; the run resumes
        # from its newest checkpoint next time.
        raise Stopped(str(error)) from error
    except (ResourceDeferred, MemoryError) as error:
        # Decision 14: a RAM limit is no result. Decided by the supervisor
        # (bounded_task), never by text the trainer wrote; a stick's work is
        # not blamed for it either.
        reason = getattr(error, "reason", "memory_alloc")
        if phase == "train":
            resources = {
                "train_memory_deferrals": deferrals + 1,
                "at_one_row": at_one_row + ((microbatch or t["batch"]) == 1),
                "last_reason": reason,
                "updated": time.time(),
            }
            write(resource_path, resources)
            if resources["at_one_row"] >= MAX_DEFERRALS_AT_ONE_ROW:
                # Too large for this machine's RAM budget even in one-row
                # steps: recorded as resource-limited, never as refuted.
                result["failed"] = f"resource_limited: {reason}: {str(error)[:200]}"
                result["resource_limited"] = True
                result["resources"] = resources
                write(result_path, result)
                return result
        raise ResourceLimited(f"{reason}: {error}", reason) from error
    except (RuntimeError, ValueError, OSError, KeyError, TypeError) as error:
        delivered = _load_untrusted(stick)
        if delivered is not None and not delivered.get("verified"):
            # Whatever a stick delivered (result or resume point) failed here:
            # never use it again and train this run locally from scratch.
            from .workergateway import abandon

            abandon(folder)
            for leftover in (stick, earlier, *folder.glob("eval-*.json"),
                             *folder.glob("stick-*.pt")):
                leftover.unlink(missing_ok=True)
            if run.exists():
                run.rename(folder / f"rejected-stick-{time.time_ns()}")
            for old in folder.glob("interrupted-*"):  # never resume stick work
                if (old / "stick.json").exists():
                    old.rename(folder / f"rejected-stick-{time.time_ns()}")
            return train_and_evaluate(home, folder, procedure, seed, splits, deadline, audit)
        # A crashing or over-budget experiment stays an isolated failure.
        result["failed"] = f"{type(error).__name__}: {str(error)[:300]}"
        if run.exists() and log.exists():
            result["log_tail"] = _tail(log)
    write(result_path, result)
    return result


def _with_cost(home, folder, procedure, seed, deadline, result):
    """A finished run without a cost (trained before decision 15, or its
    replay failed) gets it measured now; a failing replay is retried later."""
    if "failed" in result or "cost" in result:
        return result
    try:
        result["cost"] = run_cost(home, procedure, seed, deadline)
    except InterruptedError as error:
        raise Stopped(str(error)) from error
    except ResourceDeferred as error:
        raise ResourceLimited(str(error), error.reason) from error
    except (RuntimeError, ValueError, OSError) as error:
        result["cost_error"] = f"{type(error).__name__}: {str(error)[:200]}"
        return result
    result.pop("cost_error", None)
    write(Path(folder) / "result.json", result)
    return result


def _stick_curve(metrics, steps):
    """A stick's curve must hold every step 1..steps once, with finite values."""
    if [m.get("step") for m in metrics] != list(range(1, steps + 1)) or any(
        type(m.get(k)) not in (int, float) or not math.isfinite(m[k])
        for m in metrics for k in ("train_nll", "gradient_norm")
    ):
        raise ValueError("Incomplete or invalid training curve from a stick")


def mean(values):
    return sum(values) / len(values)


def summarize(results, split):
    ok = [r for r in results if "failed" not in r]
    if len(ok) != len(results):
        return None
    evaluations = [r["evaluations"][split] for r in ok]
    domains = sorted(evaluations[0]["domains"])
    return {
        "nll": mean([e["nll"] for e in evaluations]),
        "nll_per_seed": [e["nll"] for e in evaluations],
        "exact": sum(e["exact"] for e in evaluations),
        "examples": sum(e["examples"] for e in evaluations),
        "domains": {
            d: {
                "nll": mean([e["domains"][d]["nll"] for e in evaluations]),
                "exact": sum(e["domains"][d]["exact"] for e in evaluations),
                "examples": sum(e["domains"][d]["examples"] for e in evaluations),
            }
            for d in domains
        },
    }


# ---------------------------------------------------------- self-diagnosis


def diagnose(results, summary):
    curves = [r["curve"] for r in results]
    n = len(curves[0])
    late = mean([mean(c[-max(1, n // 10):]) for c in curves])
    middle = mean([mean(c[n // 2 - max(1, n // 20): n // 2 + max(1, n // 20)]) for c in curves])
    still_improving = (middle - late) / middle
    clipped = mean([r["clipped_fraction"] for r in results])
    gap = summary["nll"] - late
    domains = summary["domains"]
    weakest = max(domains, key=lambda d: domains[d]["nll"])
    findings = []
    if still_improving > 0.05 and gap < 0.5:
        findings.append({
            "weakness": "underfitting",
            "evidence": f"train NLL still falls {still_improving:.1%} over the second half; "
                        f"validation-train gap {gap:.3f}",
        })
    if clipped > 0.5:
        findings.append({
            "weakness": "unstable_updates",
            "evidence": f"{clipped:.0%} of updates hit the gradient clip",
        })
    if gap >= 0.5:
        findings.append({"weakness": "overfitting", "evidence": f"validation-train gap {gap:.3f}"})
    findings.append({
        "weakness": "weak_domain",
        "domain": weakest,
        "evidence": f"highest validation NLL {domains[weakest]['nll']:.3f} "
                    f"vs mean {summary['nll']:.3f}",
    })
    # Decision 15: compute is always a target (same quality for less).
    cost = summarize_cost(results)
    findings.append({
        "weakness": "compute_cost",
        "evidence": f"{cost['parameters']:.0f} parameters, {cost['train_flops']:.3g} training "
                    "FLOPs per run" if cost else "cost not measured",
    })
    return {
        "late_train_nll": late,
        "relative_late_improvement": still_improving,
        "clipped_fraction": clipped,
        "generalization_gap": gap,
        "validation_nll": summary["nll"],
        "weakest_domain": weakest,
        "cost": cost,
        "findings": findings,
    }


def propose(diagnosis, procedure, history, limit=4, ancestors=(), steps=None,
            max_parameters=None):
    """Bounded hypothesis grammar; past outcomes reorder and filter proposals.

    ``ancestors`` are procedures already measured as worse than their
    accepted successor; proposing them again would only repeat old results.
    ``steps`` is the home's step budget (needed for fewer-step proposals).
    With ``max_parameters`` (the parent's count under the strict cost rule of
    decision 15) larger models are not proposed: they could never pass.
    Half of ``limit`` is reserved for efficiency hypotheses (decision 15) and
    half for quality ones; a group with fewer proposals leaves its slots to
    the other.
    """
    from .modelconfig import configuration

    t, m = procedure["training"], procedure["model"]
    proposals = []

    def add(kind, change, rationale, prediction):
        candidate = copy.deepcopy(procedure)
        for path, value in change.items():
            section, key = path.split(".")
            candidate[section][key] = value
        if candidate["training"].get("steps") == steps:
            candidate["training"].pop("steps", None)  # the budget is the default
        try:
            validate_procedure(candidate, steps)
        except ValueError:
            return
        if max_parameters is not None and (
                configuration(candidate["model"]).parameters() > max_parameters):
            return
        if candidate != procedure:
            proposals.append({
                "kind": kind, "change": change, "rationale": rationale,
                "prediction": prediction, "procedure": candidate,
            })
            return proposals[-1]
        return None

    for finding in diagnosis["findings"]:
        weakness = finding["weakness"]
        if weakness == "underfitting":
            add("lr_up", {"training.lr": min(BOUNDS["lr"][1], t["lr"] * 3)},
                finding["evidence"], "faster progress within the same step budget lowers held-out NLL")
            add("depth_up", {"model.layers": min(BOUNDS["layers"][1], m["layers"] + 1)},
                finding["evidence"], "one more block adds sequential processing capacity")
            add("capacity_up", {"model.width": min(BOUNDS["width"][1], m["width"] * 2)},
                finding["evidence"], "a wider model fits more task structure per update")
            add("warmup_down", {"training.warmup": max(0, t["warmup"] // 4)},
                finding["evidence"], "shorter warmup spends more of the budget at full rate")
        elif weakness == "unstable_updates":
            add("lr_down", {"training.lr": max(BOUNDS["lr"][0], t["lr"] / 3)},
                finding["evidence"], "smaller steps reduce clipped, noisy updates")
            add("warmup_up", {"training.warmup": min(BOUNDS["warmup"][1], max(10, t["warmup"] * 2))},
                finding["evidence"], "longer warmup stabilizes early updates")
        elif weakness == "overfitting":
            add("depth_down", {"model.layers": max(BOUNDS["layers"][0], m["layers"] - 1)},
                finding["evidence"], "a shallower model generalizes better")
            add("capacity_down", {"model.width": max(BOUNDS["width"][0], m["width"] // 2)},
                finding["evidence"], "less capacity generalizes better")
        elif weakness == "weak_domain":
            add("focus", {"training.focus_domain": finding["domain"]},
                finding["evidence"], f"half of each batch from {finding['domain']} lowers its NLL")
        elif weakness == "compute_cost":
            # Three quarters of the width, snapped so the head width stays even.
            unit = 2 * m["heads"]
            width = m["width"] * 3 // 4 // unit * unit
            add("width_down", {"model.width": width},
                finding["evidence"], "a narrower model reaches about the same NLL for less compute")
            add("width_down_lr", {"model.width": width,
                                  "training.lr": min(BOUNDS["lr"][1], t["lr"] * 1.5)},
                finding["evidence"], "a narrower model with a higher rate keeps the NLL")
            add("expansion_down", {"model.expansion": m["expansion"] - 1},
                finding["evidence"], "a smaller feed-forward block costs less at about the same NLL")
            add("depth_down", {"model.layers": m["layers"] - 1},
                finding["evidence"], "one block less costs less at about the same NLL")
            if steps:
                current = t.get("steps", steps)
                fewer = current * 3 // 4
                add("steps_down", {"training.steps": fewer,
                                   "training.warmup": t["warmup"] * fewer // current},
                    finding["evidence"], "the last quarter of the steps adds little")
            smaller = t["batch"] // 2
            add("batch_down", {"training.batch": smaller,
                               "training.lr": max(BOUNDS["lr"][0],
                                                  t["lr"] * math.sqrt(smaller / t["batch"]))},
                finding["evidence"], "half the rows per update (rate scaled by the square root) "
                                     "keeps the NLL")
    parent = procedure_id(procedure)
    refuted = {
        r["candidate_id"] for r in history
        if r.get("event") == "experiment" and r.get("parent_id") == parent and not r.get("accepted")
        and not _resource_failure(r)  # a RAM limit refutes nothing (decision 14)
    }
    known = refuted | {procedure_id(a) for a in ancestors}
    tried = [r for r in history
             if r.get("event") == "experiment" and r.get("parent_id") == parent
             and not r.get("accepted") and isinstance(r.get("change"), dict)]

    def saving(r):
        """Compute saved by a record within the NLL tolerance, else None."""
        v = r.get("validation") or {}
        if v.get("relative_cost_saving") is None:
            return None
        return v["relative_cost_saving"] if v["relative_nll_gain"] >= -EFFICIENCY_NLL_TOLERANCE else None

    def combine(kind, records, value, label, prediction):
        # Composition: two changes that each helped on this parent, but too
        # little to pass, are tried together (new hypothesis from UGIN's own
        # results). Pairs go in order of effect; the first one not tried yet
        # is proposed.
        ranked = sorted(records, key=lambda r: -value(r))
        pairs = ((a, b) for i, a in enumerate(ranked) for b in ranked[i + 1:]
                 if not set(a["change"]) & set(b["change"]))
        for first, second in pairs:
            combined = add(
                kind, {**first["change"], **second["change"]},
                f"{first['kind']} ({value(first):+.1%}) and {second['kind']} "
                f"({value(second):+.1%}) each {label}", prediction)
            if combined is None:
                continue
            if procedure_id(combined["procedure"]) in known or any(
                procedure_id(q["procedure"]) == procedure_id(combined["procedure"])
                for q in proposals[:-1]
            ):
                proposals.pop()  # already measured or proposed: try the next pair
                continue
            return

    combine("combine", [r for r in tried if (r.get("relative_validation_gain") or 0) > 0],
            lambda r: r["relative_validation_gain"],
            "helped but stayed below the acceptance rule",
            "independent improvements add up to a gain that passes the rule")
    combine("combine_cost", [r for r in tried
                             if 0 < (saving(r) or 0) < MIN_RELATIVE_COST_SAVING],
            saving, f"saved compute within the NLL tolerance, but less than "
                    f"{MIN_RELATIVE_COST_SAVING:.0%}",
            "independent savings add up to one that passes the efficiency rule")
    effect: dict[str, list[float]] = {}
    savings: dict[str, list[float | None]] = {}
    for r in history:
        if r.get("event") == "experiment" and r.get("relative_validation_gain") is not None:
            effect.setdefault(r["kind"], []).append(r["relative_validation_gain"])
        if r.get("event") == "experiment" and (r.get("validation") or {}).get(
                "relative_cost_saving") is not None:
            savings.setdefault(r["kind"], []).append(saving(r))
    unique: list[dict[str, Any]] = []
    for p in proposals:
        cid = procedure_id(p["procedure"])
        if cid in known or any(procedure_id(q["procedure"]) == cid for q in unique):
            continue
        p["candidate_id"] = cid
        p["prior_mean_gain"] = mean(effect[p["kind"]]) if p["kind"] in effect else None
        if p["kind"] in EFFICIENCY_KINDS:
            within = [s for s in savings.get(p["kind"], []) if s is not None]
            p["prior_mean_saving"] = mean(within) if within else None
        unique.append(p)
    # Meta-learning: kinds that helped before are tried first; unknown kinds
    # rank above kinds that hurt (efficiency: that never stayed in tolerance).
    quality = sorted((p for p in unique if p["kind"] not in EFFICIENCY_KINDS),
                     key=lambda p: -(p["prior_mean_gain"] or 0.0))
    efficient = sorted((p for p in unique if p["kind"] in EFFICIENCY_KINDS),
                       key=lambda p: -p["prior_mean_saving"] if p["prior_mean_saving"]
                       is not None else float(p["kind"] in savings))
    quality = quality[:max(limit // 2, limit - len(efficient))]
    return quality + efficient[:limit - len(quality)]


def _cost_rule():
    return (f"cost not above the reference; quality: gain>={MIN_RELATIVE_GAIN:.0%}, every seed "
            f"better; or efficiency: training cost >={MIN_RELATIVE_COST_SAVING:.0%} lower, NLL "
            f"at most {EFFICIENCY_NLL_TOLERANCE:.0%} worse than reference and quality anchor, "
            f"no seed more than {EFFICIENCY_NLL_TOLERANCE:.0%} worse; both: no domain worse than "
            f"{MAX_DOMAIN_REGRESSION:.0%}, exact not lower")


def compare(reference, candidate, ref_cost=None, cand_cost=None, anchor=None, objective=None):
    """Paired comparison on one split; returns the decision record.

    Without costs this is the quality rule alone. With costs (decision 15)
    the candidate may cost no more than the reference (training FLOPs and
    parameters) and passes on the quality path or the efficiency path;
    ``objective`` holds a comparison to the path chosen at selection.
    ``anchor``: this split's NLL at the last quality acceptance, which
    efficiency steps may never drift from by more than the tolerance in total.
    Without any cost (runs from before decision 15, or a failed replay on
    both sides, which is retried) the quality rule alone applies, as before;
    a cost missing on one side passes nothing.
    """
    gain = (reference["nll"] - candidate["nll"]) / reference["nll"]
    seeds = list(zip(reference["nll_per_seed"], candidate["nll_per_seed"]))
    per_seed = [r > c for r, c in seeds]
    regressions = {
        d: (candidate["domains"][d]["nll"] - v["nll"]) / v["nll"]
        for d, v in reference["domains"].items()
    }
    worst = max(regressions.values())
    passed = (
        gain >= MIN_RELATIVE_GAIN
        and all(per_seed)
        and worst <= MAX_DOMAIN_REGRESSION
        and candidate["exact"] >= reference["exact"]
    )
    record = {
        "relative_nll_gain": gain,
        "every_seed_better": all(per_seed),
        "worst_domain_regression": worst,
        "domain_regressions": regressions,
        "exact_reference": reference["exact"],
        "exact_candidate": candidate["exact"],
        "examples": reference["examples"],
        "passed": passed,
        "rule": f"gain>={MIN_RELATIVE_GAIN:.0%}, every seed better, no domain worse than "
                f"{MAX_DOMAIN_REGRESSION:.0%}, exact not lower",
    }
    if ref_cost is None and cand_cost is None and objective != "efficiency":
        return record
    tolerance = EFFICIENCY_NLL_TOLERANCE
    known = ref_cost is not None and cand_cost is not None
    saving = 1 - cand_cost["train_flops"] / ref_cost["train_flops"] if known else None
    affordable = known and (cand_cost["train_flops"] <= ref_cost["train_flops"]
                            and cand_cost["parameters"] <= ref_cost["parameters"])
    drift = candidate["nll"] / anchor - 1 if anchor else None
    paths = {
        "quality": passed and affordable,
        "efficiency": bool(
            affordable and saving >= MIN_RELATIVE_COST_SAVING and gain >= -tolerance
            and (drift is None or drift <= tolerance)
            and all(c <= r * (1 + tolerance) for r, c in seeds)
            and worst <= MAX_DOMAIN_REGRESSION
            and candidate["exact"] >= reference["exact"]
        ),
    }
    if objective is None:
        objective = next((p for p in paths if paths[p]), None)
    record.update({
        "passed": bool(objective and paths[objective]),
        "objective": objective,
        "dominating": paths["quality"] and saving > 0,
        "relative_cost_saving": saving,
        "anchor_drift": drift,
        "reference_cost": ref_cost,
        "candidate_cost": cand_cost,
        "rule": _cost_rule(),
    })
    return record


# --------------------------------------------------------------------- cycle


def _check(home, deadline):
    if read(Path(home) / "request.json")["desired"] == "stop":
        raise Stopped("owner stop")
    if time.monotonic() >= deadline:
        raise Stopped("cycle time budget exhausted")


def _unfinished(home, parent):
    """The last cycle, if it was interrupted and still builds on ``parent``."""
    cycles = sorted(Path(home, "cycles").glob("c[0-9][0-9][0-9][0-9]"))
    if not cycles or not (cycles[-1] / "cycle.json").exists():
        return None
    log = read(cycles[-1] / "cycle.json")
    if "finished" in log or log.get("parent_version") != parent["version"]:
        return None
    return cycles[-1], log


def _withdraw_open(sticks, root, keep=None):
    """Cancel stick jobs under ``root`` that no run will collect any more."""
    if sticks is None:
        return
    from .workergateway import StickPool, gateway_home, read_marker

    if not gateway_home(sticks).exists():
        return
    pool = None
    for marker in Path(root).rglob("remote-job.json"):
        if keep is not None and marker.is_relative_to(keep):
            continue
        record = read_marker(marker.parent)
        if not record.get("consumed") and not (marker.parent / "result.json").exists():
            pool = pool or StickPool(sticks)
            pool.withdraw(marker.parent)


def _parameters(procedure):
    from .modelconfig import configuration

    return configuration(procedure["model"]).parameters()


def _rank(experiment):
    """Selection order (decision 15): dominating (better and cheaper), then
    quality by gain, then efficiency by saving; ties by candidate id."""
    h, _, _, record = experiment
    v = record["validation"]
    if v.get("objective", "quality") == "quality":
        return (0 if v.get("dominating") else 1, -v["relative_nll_gain"], h["candidate_id"])
    return (2, -v["relative_cost_saving"], h["candidate_id"])


def exhausted(home):
    """The champion's last finished diagnosis (training is deterministic, so a
    new reference would repeat it) leaves no untried hypothesis: a record, or
    None. Changes with the champion and with the knowledge."""
    home = Path(home)
    parent = champion(home)
    if parent["status"] != "accepted":
        return None
    for path in sorted(home.glob("cycles/c[0-9][0-9][0-9][0-9]/cycle.json"), reverse=True):
        log = read(path)
        if log.get("parent_version") != parent["version"] or "finished" not in log \
                or "diagnosis" not in log:
            continue
        diagnosis = copy.deepcopy(log["diagnosis"])
        if not any(f["weakness"] == "compute_cost" for f in diagnosis["findings"]):
            # Diagnosed before decision 15: cost was a target all along.
            diagnosis["findings"].append({"weakness": "compute_cost", "evidence": "earlier cycle"})
        history = knowledge(home)
        if propose(diagnosis, parent["procedure"], history, ancestors=ancestors(home, parent),
                   steps=read(home / "settings.json")["steps"],
                   max_parameters=_parameters(parent["procedure"])):
            return None
        return {"version": parent["version"], "procedure_id": procedure_id(parent["procedure"]),
                "cycle": log["cycle"], "knowledge_records": len(history), "at": time.time()}
    return None


def prune(home):
    """Disk for unlimited operation: in finished cycles, checkpoints and
    interrupted, rejected or staged run folders go; results, curves, logs and
    evaluations stay. Never removed: anything a v*.evidence.json lists, and for
    versions without a seal everything their acceptance relied on (reference,
    selected candidate, confirmation runs). Returns the bytes freed."""
    import shutil

    home = Path(home)
    keep = set()
    for entry_path in _version_files(home):
        seal = entry_path.with_name(entry_path.stem + ".evidence.json")
        entry = read(entry_path)
        if seal.exists():
            keep |= {home / name for name in read(seal)}
        elif entry.get("cycle") and (home / f"cycles/c{entry['cycle']:04d}/cycle.json").exists():
            cycle = home / "cycles" / f"c{entry['cycle']:04d}"
            if (read(cycle / "cycle.json").get("decision") or {}).get("selected"):
                keep |= set(_evidence_files(home, int(entry_path.stem[1:])))
    freed = 0
    for cycle in sorted((home / "cycles").glob("c[0-9][0-9][0-9][0-9]")):
        if not (cycle / "cycle.json").exists() or "finished" not in read(cycle / "cycle.json"):
            continue  # an unfinished cycle resumes from these files
        for top, dirs, files in os.walk(cycle):  # never follows links
            top = Path(top)
            for name in list(dirs):
                path = top / name
                if name.startswith(("interrupted-", "rejected-", "stick-run-")) \
                        and not path.is_symlink() and not any(k.is_relative_to(path) for k in keep):
                    freed += sum(os.lstat(Path(t, f)).st_size
                                 for t, _, fs in os.walk(path) for f in fs)
                    shutil.rmtree(path)
                    dirs.remove(name)
            for name in files:
                path = top / name
                if name.endswith(".pt") and path not in keep:
                    freed += os.lstat(path).st_size
                    path.unlink()
    return freed


def cycle_running(home):
    """True while a cycle of this home holds cycle.lock (kernel flock)."""
    import fcntl

    path = Path(home) / "cycle.lock"
    if not path.exists():
        return False
    with path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        return False


def run_cycle(home, max_seconds=1800, sticks=None, offload=True):
    """One cycle. ``sticks``: UGIN data folder of the stick gateway; with
    ``offload`` online sticks then train reference and experiment runs in
    parallel (never the confirmation runs, so no stick result alone can get a
    change accepted). Stick jobs nobody will collect are always withdrawn.
    Only one cycle per home runs at a time (CLI, continuous runner)."""
    home = Path(home)
    from .flowlock import exclusive

    with (home / "cycle.lock").open("a+") as lock:
        try:
            exclusive(lock)
        except OSError:
            raise RuntimeError("Self-improvement cycle already running") from None
        return _run_cycle(home, max_seconds, sticks, offload)


def _run_cycle(home, max_seconds, sticks, offload):
    recover(home)
    settings = read(home / "settings.json")
    if digest(home / "data.sqlite") != settings["data_sha256"]:
        raise ValueError("Fixed self-improvement dataset changed")
    deadline = time.monotonic() + max_seconds
    # Re-check the accepted champion's evidence before building on it.
    current = champion(home)
    verified = verify(home) if current["status"] == "accepted" else None
    parent = champion(home)
    unfinished = _unfinished(home, parent)
    if unfinished:
        # Continue an interrupted cycle: finished runs are reused from disk.
        folder, log = unfinished
        number = log["cycle"]
        log.setdefault("interruptions", []).append(
            {k: log.pop(k) for k in ("stopped", "stop_reason", "resource_limited") if k in log}
            | {"resumed": time.time()}
        )
    else:
        spent = exhausted(home)
        if spent:
            # Nothing untried is left for this champion: no cycle, and no
            # reference retraining, until the champion or the knowledge changes.
            write(home / "exhausted.json", spent)
            return {"exhausted": spent, "parent_version": parent["version"]}
        number = len(list((home / "cycles").iterdir())) + 1
        folder = home / "cycles" / f"c{number:04d}"
        folder.mkdir()
        log = {"cycle": number, "started": time.time(), "parent_version": parent["version"],
               "parent_procedure": parent["procedure"]}
    log["verify_before"] = verified
    write(folder / "cycle.json", log)
    seeds = settings["seeds"]
    # Confirmation seeds differ per cycle and are never used for selection.
    confirm_seeds = [s + 100 * number for s in settings["confirm_seeds"]]
    audit = fresh_audit(home, number)
    info = folder / "audit-info.json"  # absent for cycles started before 021 phase 5
    log["audit"] = (read(info) if info.exists() else {}) | (
        {"sha256": digest(audit)} if audit else {})
    # Without an audit set nothing can be accepted in this cycle (see below).
    with_audit = ("audit",) if audit else ()
    pool = None
    if sticks is not None and offload:
        from .workergateway import StickPool

        pool = StickPool.online(sticks)
        log["sticks_online"] = pool is not None
    # Jobs of abandoned cycles, and of this one if it continues without sticks.
    _withdraw_open(sticks, home / "cycles", keep=folder if pool is not None else None)
    try:
        # 1. Reference: unchanged champion procedure.
        _offer(pool, home, [(folder / "reference" / f"seed-{s}", parent["procedure"], s)
                            for s in seeds])
        reference = [
            train_and_evaluate(home, folder / "reference" / f"seed-{s}", parent["procedure"], s,
                               ("validation", "sealed", *with_audit), deadline, audit, pool)
            for s in seeds
        ]
        reference_val = summarize(reference, "validation")
        if reference_val is None:
            limited = [r for r in reference if r.get("resource_limited")]
            if limited:
                # Not a failed cycle: retry these runs on the next resume.
                for r in limited:
                    path = folder / "reference" / f"seed-{r['seed']}" / "result.json"
                    path.rename(path.with_name(f"resource-limited-{time.time_ns()}.json"))
                raise ResourceLimited("Reference training is waiting for free RAM")
            raise ValueError("Reference training failed; see cycle folder")
        # Decision 15: costs measured here, and the quality level the
        # efficiency steps may not drift from (champions accepted before it
        # carry none: their own measurement, deterministic, stands in).
        reference_cost = summarize_cost(reference)
        anchor = parent.get("quality_anchor") or {
            split: summarize(reference, split)["nll"] for split in ("validation", "sealed")
        } | {"version": parent["version"]}
        log["reference_cost"] = reference_cost
        log["quality_anchor"] = anchor
        # 2. Self-diagnosis and hypotheses.
        diagnosis = diagnose(reference, reference_val)
        log["diagnosis"] = diagnosis
        history = knowledge(home)
        hypotheses = propose(
            diagnosis, parent["procedure"], history, limit=HYPOTHESES_PER_CYCLE,
            ancestors=ancestors(home, parent), steps=settings["steps"],
            max_parameters=_parameters(parent["procedure"]),
        )
        log["hypotheses"] = [{k: v for k, v in h.items() if k != "procedure"} for h in hypotheses]
        write(folder / "cycle.json", log)
        # 3. Isolated experiments, selection on validation only.
        _offer(pool, home, [(folder / "candidates" / h["candidate_id"] / f"seed-{s}",
                             h["procedure"], s) for h in hypotheses for s in seeds])
        experiments = []
        for h in hypotheses:
            _check(home, deadline)
            runs = [
                train_and_evaluate(home, folder / "candidates" / h["candidate_id"] / f"seed-{s}",
                                   h["procedure"], s, ("validation",), deadline, pool=pool)
                for s in seeds
            ]
            val = summarize(runs, "validation")
            record = {
                "event": "experiment", "cycle": number, "kind": h["kind"],
                "candidate_id": h["candidate_id"], "parent_id": procedure_id(parent["procedure"]),
                "change": h["change"], "failed": val is None,
                "failures": [r["failed"] for r in runs if "failed" in r],
            }
            if any(r.get("resource_limited") for r in runs):
                record["resource_limited"] = True  # never counted as refuted
            if val is not None:
                cost = summarize_cost(runs)
                record["validation"] = compare(reference_val, val, reference_cost, cost,
                                               anchor["validation"])
                record["relative_validation_gain"] = record["validation"]["relative_nll_gain"]
                if record["validation"].get("objective"):
                    record["objective"] = record["validation"]["objective"]
                if cost is not None:
                    record["cost"] = cost
                    record["relative_cost_saving"] = record["validation"]["relative_cost_saving"]
                record["quality_anchor"] = anchor
            experiments.append((h, runs, val, record))
        log["experiments"] = [r for *_, r in experiments]
        write(folder / "cycle.json", log)
        viable = [e for e in experiments if e[2] is not None and e[3]["validation"]["passed"]]
        best = min(viable, key=_rank) if viable else None
        decision: dict[str, Any] = {"selected": None, "accepted": False}
        if best is not None:
            h, runs, _, record = best
            objective = record["validation"].get("objective", "quality")
            decision["selected"] = h["candidate_id"]
            decision["objective"] = objective
            # 4. Unknown tasks: sealed families never used for training/selection.
            for s, run in zip(seeds, runs):
                train_and_evaluate(home, folder / "candidates" / h["candidate_id"] / f"seed-{s}",
                                   h["procedure"], s, ("validation", "sealed", *with_audit),
                                   deadline, audit)
            runs = [read(folder / "candidates" / h["candidate_id"] / f"seed-{s}" / "result.json")
                    for s in seeds]
            cost = summarize_cost(runs)
            decision.update(cost=cost, reference_cost=reference_cost, quality_anchor=anchor)
            a, new_sealed = summarize(reference, "sealed"), summarize(runs, "sealed")
            sealed = (compare(a, new_sealed, reference_cost, cost, anchor["sealed"], objective)
                      if a and new_sealed else {"passed": False, "failed": True})
            decision["sealed"] = sealed
            # Fresh tasks of this cycle: no regression allowed (efficiency:
            # at most the tolerance).
            floor = 0 if objective == "quality" else -EFFICIENCY_NLL_TOLERANCE
            a = summarize(reference, "audit") if audit else None
            b = summarize(runs, "audit") if audit else None
            if a and b:
                fresh = compare(a, b)
                fresh["passed"] = fresh["relative_nll_gain"] >= floor
            else:
                fresh = {"passed": False,
                         "unavailable": "no audit set" if not audit else "audit evaluation failed"}
            fresh["rule"] = ("untrained audit families of this cycle: NLL not worse" if not floor
                             else f"untrained audit families of this cycle: NLL at most "
                                  f"{-floor:.0%} worse")
            decision["fresh_audit"] = fresh
            if sealed["passed"] and fresh["passed"]:
                # 5. Provisional acceptance, then confirmation with fresh seeds.
                version = _next_version(home)
                entry = {
                    "version": version, "procedure": h["procedure"], "parent": parent["version"],
                    "status": "provisional", "hypothesis": h["kind"], "change": h["change"],
                    "cycle": number, "objective": objective, "cost": cost,
                    # A quality step sets the new anchor; efficiency keeps it.
                    "quality_anchor": anchor if objective == "efficiency" else {
                        "validation": summarize(runs, "validation")["nll"],
                        "sealed": new_sealed["nll"], "version": version},
                    "evidence": {"validation": record["validation"], "sealed": sealed,
                                 "fresh_audit": fresh},
                }
                write(home / "versions" / f"v{version:04d}.json", entry)
                _set_champion(home, version)
                _check(home, deadline)
                confirm_ref, confirm_new = [], []
                for s in confirm_seeds:
                    confirm_ref.append(train_and_evaluate(
                        home, folder / "confirm" / "reference" / f"seed-{s}", parent["procedure"], s,
                        ("sealed",), deadline))
                    confirm_new.append(train_and_evaluate(
                        home, folder / "confirm" / h["candidate_id"] / f"seed-{s}", h["procedure"], s,
                        ("sealed",), deadline))
                a, b = summarize(confirm_ref, "sealed"), summarize(confirm_new, "sealed")
                # Same path as the selection; fresh seeds have no anchor.
                confirmation = compare(
                    a, b, summarize_cost(confirm_ref), summarize_cost(confirm_new),
                    objective=objective,
                ) if a and b else {"passed": False, "failed": True}
                decision["confirmation"] = confirmation
                if confirmation["passed"]:
                    entry["status"] = "accepted"
                    entry["evidence"]["confirmation"] = confirmation
                    entry["accepted_at"] = time.time()
                    write(home / "versions" / f"v{version:04d}.json", entry)
                    decision["accepted"] = True
                    decision["version"] = version
                else:
                    rollback(home, reason="confirmation with fresh seeds failed")
                    decision["rolled_back"] = version
        for h, _, _, record in experiments:
            record["accepted"] = decision["accepted"] and decision["selected"] == h["candidate_id"]
            record["at"] = time.time()
            _learn(home, record)
        log["decision"] = decision
        log["confirm_seeds"] = confirm_seeds
        log["finished"] = time.time()
        log["champion_after"] = champion(home)["version"]
        write(folder / "cycle.json", log)
        if decision["accepted"]:
            _seal_evidence(home, decision["version"])
        # Not in the (sealed) cycle log: only reported.
        log["pruned_bytes"] = prune(home)
        return log
    except BaseException as reason:
        _withdraw_open(sticks, folder)  # nothing keeps running on a friend's PC
        if not isinstance(reason, Stopped):
            raise
        log["stopped"] = time.time()
        log["stop_reason"] = str(reason)
        if isinstance(reason, ResourceLimited):
            log["resource_limited"] = reason.reason  # retry later, not an error
        write(folder / "cycle.json", log)
        recover(home)
        return log


def _evidence_files(home, version):
    entry = read(Path(home) / "versions" / f"v{version:04d}.json")
    cycle = Path(home) / "cycles" / f"c{entry['cycle']:04d}"
    selected = read(cycle / "cycle.json")["decision"]["selected"]
    files = [Path(home) / "versions" / f"v{version:04d}.json", cycle / "cycle.json"]
    # Reference, selected candidate and both confirmation groups: results,
    # their checkpoints and every evaluation report; plus the fresh audit set.
    groups = [cycle / "reference", cycle / "candidates" / selected,
              *sorted((cycle / "confirm").glob("*"))]
    for group in groups:
        for path in sorted(group.glob("seed-*/result.json")):
            files.append(path)
            if read(path).get("checkpoint"):
                files.append(Path(home) / read(path)["checkpoint"])
            files += sorted(path.parent.glob("eval-*.json"))
    files += [p for p in (cycle / "audit.sqlite",) if p.exists()]
    return files


def _seal_evidence(home, version):
    """Digests of everything the acceptance relied on (checked by verify)."""
    home = Path(home)
    write(
        home / "versions" / f"v{version:04d}.evidence.json",
        {str(p.relative_to(home)): digest(p) for p in _evidence_files(home, version)},
    )


def verify(home):
    """Check that the accepted champion's evidence is intact; roll back if not.

    Versions accepted since 0.21 have a sealed digest list covering version
    file, cycle log, result files and checkpoints. Older versions fall back to
    checking the selected checkpoints against their result files.
    """
    home = Path(home)
    current = champion(home)
    if current["status"] != "accepted":
        raise ValueError("Champion not accepted")
    if current["parent"] is None:
        return {"version": 0, "verified": True, "note": "initial default"}
    sealed = home / "versions" / f"v{current['version']:04d}.evidence.json"
    checked = []
    if sealed.exists():
        for name, expected in read(sealed).items():
            path = home / name
            intact = path.is_file() and digest(path) == expected
            checked.append({"file": name, "intact": intact})
        scope = "sealed digests"
    else:
        cycle = home / "cycles" / f"c{current['cycle']:04d}"
        selected = read(cycle / "cycle.json")["decision"]["selected"]
        for path in sorted((cycle / "candidates" / selected).glob("seed-*/result.json")):
            result = read(path)
            checkpoint = home / result["checkpoint"]
            checked.append({"file": result["checkpoint"],
                            "intact": digest(checkpoint) == result["checkpoint_sha256"]})
        scope = "legacy: selected checkpoints only"
    if not all(c["intact"] for c in checked):
        rollback(home, reason="accepted evidence changed")
        return {"version": current["version"], "verified": False, "scope": scope,
                "checked": checked}
    return {"version": current["version"], "verified": True, "scope": scope,
            "checked": checked, "procedure": current["procedure"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--home", default=os.environ.get("UGIN_SELFIMPROVE_HOME"))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init")
    p.add_argument("--level", type=int, default=2)
    p.add_argument("--steps", type=int, default=200)
    p = sub.add_parser("cycle")
    p.add_argument("--max-seconds", type=int, default=1800)
    p.add_argument("--sticks", default=os.environ.get("UGIN_HOME"),
                   help="UGIN data folder of the stick gateway (default UGIN_HOME)")
    p.add_argument("--no-sticks", action="store_true")
    for name in ("status", "verify", "recover", "rollback", "pause", "resume", "stop"):
        sub.add_parser(name)
    args = parser.parse_args()
    if not args.home:
        raise SystemExit("--home or UGIN_SELFIMPROVE_HOME required")
    home = Path(args.home).absolute()
    if args.command == "init":
        result = initialize(home, args.level, args.steps)
    elif args.command == "cycle":
        command(home, "run")
        # Default: the UGIN data folder that holds this home and a stick gateway.
        sticks = args.sticks or (home.parent if (home.parent / "sticks").is_dir() else None)
        result = run_cycle(home, args.max_seconds, sticks, offload=not args.no_sticks)
    elif args.command == "status":
        result = status(home)
    elif args.command == "verify":
        result = verify(home)
    elif args.command == "recover":
        result = {"rolled_back": recover(home), **status(home)}
    elif args.command == "rollback":
        result = rollback(home)
    else:
        command(home, {"pause": "pause", "resume": "run", "stop": "stop"}[args.command])
        result = status(home)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

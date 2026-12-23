"""Owner topic wishes with prerequisite interleaving (decision 14/15).

State lives in <learning home>/topics.json (atomic, canonical JSON), never in the
hash-pinned plan. Owner commands and the supervisor serialise through a flock on
topics.lock. Scheduling uses validation metrics only; sealed data is never read.
"""

import math
import os
import unicodedata
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

from .common import atomic_write, canonical, digest, now, read_json

DEFAULTS = Path(__file__).resolve().parent.parent / "config" / "topics-default.json"
THRESHOLDS = {"exact_ratio": 0.8, "min_examples": 4, "streak": 2, "interleave": 2}
MAX_WISHES, MAX_NODES, MAX_PREREQUISITES = 64, 256, 16
KINDS = ("prerequisite", "interleave", "wish", "fallback", "none")


def valid_name(name):
    return (
        isinstance(name, str)
        and 1 <= len(name) <= 80
        and len(name.encode("utf-8")) <= 100
        and name == name.strip()
        and not any(unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") for c in name)
    )


def check_name(name):
    if not valid_name(name):
        raise ValueError(
            "Ungültiger Themenname (1-80 Zeichen, höchstens 100 Byte, keine Steuerzeichen)"
        )
    return name


def check_graph(graph):
    if not isinstance(graph, dict) or len(graph) > MAX_NODES:
        raise ValueError("Ungültiger Voraussetzungsgraph")
    for name, items in graph.items():
        check_name(name)
        if (
            not isinstance(items, list)
            or len(items) > MAX_PREREQUISITES
            or len(set(items)) != len(items)
            or name in items
        ):
            raise ValueError("Ungültige Voraussetzungen für " + name)
        for item in items:
            check_name(item)
    for name in graph:
        order(graph, name)
    return graph


def order(graph, name):
    """Prerequisite closure of name, deepest first (a valid topological order)."""
    state, seen, post = {}, {}, []

    def visit(node):
        state[node] = 1
        seen.setdefault(node, len(seen))
        for item in graph.get(node, ()):
            if state.get(item) == 1:
                raise ValueError("Zyklus in den Voraussetzungen bei " + item)
            if item not in state:
                visit(item)
        state[node] = 2
        post.append(node)

    visit(name)
    depth = {name: 0}
    for node in reversed(post):  # dependents before their prerequisites
        for item in graph.get(node, ()):
            depth[item] = max(depth.get(item, 0), depth[node] + 1)
    return sorted((n for n in post if n != name), key=lambda n: (-depth[n], seen[n]))


def defaults(path=None):
    path = Path(path or DEFAULTS)
    if not path.is_file():
        return {}
    data = read_json(path)
    if not isinstance(data, dict) or data.get("schema") != 1:
        raise ValueError("Ungültige Standard-Voraussetzungen")
    return check_graph(data.get("prerequisites", {}))


def empty():
    return {
        "schema": 1,
        "wishes": [],
        "prerequisites": {},
        "progress": {},
        "thresholds": dict(THRESHOLDS),
        "schedule": {"prerequisite_rounds": 0, "pending": None, "observed": None},
    }


def _number(value, low=0.0, high=math.inf):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and low <= value <= high
    )


def validate(data):
    bad = ValueError("Ungültige Themenliste topics.json")
    if not isinstance(data, dict) or set(data) != set(empty()) or data["schema"] != 1:
        raise bad
    wishes = data["wishes"]
    if not isinstance(wishes, list) or len(wishes) > MAX_WISHES:
        raise bad
    names = set()
    for item in wishes:
        if (
            not isinstance(item, dict)
            or set(item) != {"name", "added", "status", "mastered_at"}
            or not valid_name(item["name"])
            or item["name"].casefold() in names
            or not _number(item["added"])
            or item["status"] not in ("open", "mastered")
            or (item["mastered_at"] is not None and not _number(item["mastered_at"]))
        ):
            raise bad
        names.add(item["name"].casefold())
    check_graph(data["prerequisites"])
    progress = data["progress"]
    if not isinstance(progress, dict) or len(progress) > MAX_NODES:
        raise bad
    for name, item in progress.items():
        if (
            not valid_name(name)
            or not isinstance(item, dict)
            or set(item) != {"rounds", "streak", "last_examples", "last_exact_ratio", "last_nll"}
            or any(type(item[k]) is not int or item[k] < 0 for k in ("rounds", "streak", "last_examples"))
            or not _number(item["last_exact_ratio"], 0.0, 1.0)
            or (item["last_nll"] is not None and not _number(item["last_nll"], -math.inf))
        ):
            raise bad
    t = data["thresholds"]
    if (
        not isinstance(t, dict)
        or set(t) != set(THRESHOLDS)
        or not _number(t["exact_ratio"], 0.0, 1.0)
        or any(type(t[k]) is not int for k in ("min_examples", "streak", "interleave"))
        or not 1 <= t["min_examples"] <= 4096
        or not 1 <= t["streak"] <= 64
        or not 0 <= t["interleave"] <= 64
    ):
        raise bad
    s = data["schedule"]
    pending = s.get("pending") if isinstance(s, dict) else None
    if (
        not isinstance(s, dict)
        or set(s) != {"prerequisite_rounds", "pending", "observed"}
        or type(s["prerequisite_rounds"]) is not int
        or s["prerequisite_rounds"] < 0
        or (s["observed"] is not None and not isinstance(s["observed"], str))
        or (
            pending is not None
            and (
                not isinstance(pending, dict)
                or set(pending) != {"focus", "kind", "wish", "round", "reason"}
                or pending["kind"] not in KINDS
                or not (pending["focus"] is None or valid_name(pending["focus"]))
                or not (pending["wish"] is None or valid_name(pending["wish"]))
                or not isinstance(pending["reason"], str)
                or not (pending["round"] is None or type(pending["round"]) is int)
            )
        )
    ):
        raise bad
    return data


@contextmanager
def _locked(home):
    import fcntl  # lazy: keeps valid_name importable where fcntl is missing

    home = Path(home)
    home.mkdir(parents=True, exist_ok=True)
    fd = os.open(home / "topics.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield home / "topics.json"
    finally:
        os.close(fd)


def _load(path):
    return validate(read_json(path)) if path.is_file() else empty()


def _save(path, data):
    atomic_write(path, canonical(validate(data)))


def prerequisites(home, default_path=None):
    """Shipped default graph merged with owner overrides (override replaces entry)."""
    with _locked(home) as path:
        return _merged(_load(path), default_path)


def graph(home, default_path=None):
    """Lockless read-only view for other processes (the acquirer): never
    creates files; a missing or corrupt topics.json gives the defaults."""
    try:
        path = Path(home) / "topics.json" if home else None
        return _merged(_load(path) if path else empty(), default_path)
    except (OSError, ValueError):
        try:
            return defaults(default_path)
        except (OSError, ValueError):
            return {}


def _merged(data, default_path=None):
    graph = dict(defaults(default_path))
    graph.update(data["prerequisites"])
    return check_graph(graph)


def _resolve(data, name, default_path=None):
    """Names are case-insensitive: reuse an existing wish's or graph node's spelling."""
    folded = name.casefold()
    for item in data["wishes"]:
        if item["name"].casefold() == folded:
            return item["name"]
    graph = _merged(data, default_path)
    nodes = sorted(set(graph) | {n for items in graph.values() for n in items})
    return next((n for n in nodes if n.casefold() == folded), name)


def wish(home, name, prerequisites=None, default_path=None):
    """Owner wish; idempotent. prerequisites=None keeps the current graph entry.

    A case variant of an existing wish or graph node uses the stored spelling.
    """
    check_name(name)
    if prerequisites is not None:
        prerequisites = list(prerequisites)
    with _locked(home) as path:
        data = _load(path)
        name = _resolve(data, name, default_path)
        if prerequisites is not None:
            data["prerequisites"][name] = prerequisites
            _merged(data, default_path)  # rejects cycles and invalid names
        if not any(w["name"].casefold() == name.casefold() for w in data["wishes"]):
            if len(data["wishes"]) >= MAX_WISHES:
                raise ValueError("Zu viele Lernwünsche")
            data["wishes"].append(
                {"name": name, "added": now(), "status": "open", "mastered_at": None}
            )
        _save(path, data)
    return status(home, default_path)


def remove(home, name, default_path=None):
    """Remove a wish and its owner prerequisite override; progress is kept."""
    check_name(name)
    with _locked(home) as path:
        data = _load(path)
        folded = name.casefold()
        before = len(data["wishes"])
        data["wishes"] = [w for w in data["wishes"] if w["name"].casefold() != folded]
        data["prerequisites"] = {
            k: v for k, v in data["prerequisites"].items() if k.casefold() != folded
        }
        _merged(data, default_path)  # the restored default entry must not form a cycle
        if len(data["wishes"]) != before or path.is_file():
            _save(path, data)  # never create an empty file just for a no-op
    return status(home, default_path)


def _mastered(data, name):
    return (
        data["progress"].get(name, {}).get("streak", 0) >= data["thresholds"]["streak"]
    )


def status(home, default_path=None):
    with _locked(home) as path:
        data = _load(path)
        graph = _merged(data, default_path)
    active = next((w["name"] for w in data["wishes"] if w["status"] == "open"), None)
    wishes = []
    for item in data["wishes"]:
        state = item["status"]
        if state == "open":
            state = "active" if item["name"] == active else "waiting"
        wishes.append(
            {
                "name": item["name"],
                "added": item["added"],
                "status": state,
                "mastered_at": item["mastered_at"],
                "prerequisites": [
                    {
                        "name": p,
                        "mastered": _mastered(data, p),
                        "streak": data["progress"].get(p, {}).get("streak", 0),
                    }
                    for p in order(graph, item["name"])
                ],
            }
        )
    return {
        "wishes": wishes,
        "prerequisites": graph,
        "progress": data["progress"],
        "thresholds": data["thresholds"],
        "last_focus": data["schedule"]["pending"],
        "prerequisite_rounds": data["schedule"]["prerequisite_rounds"],
    }


def _deficits(previous_report, train):
    """Missed share of answerable review items (validation plus recall) per
    domain, from a report with strata; {} for older reports."""
    layers = previous_report.get("strata") if isinstance(previous_report, dict) else None
    try:
        validation = layers["validation"]["domains"]
        recall = layers.get("recall", {}).get("domains", {})
        result = {}
        for name in sorted(set(validation) & train):
            v, r = validation[name], recall.get(name, {})
            total = v["reachable"] + r.get("examples", 0)
            solved = v["reachable_exact"] + r.get("exact", 0)
            if type(total) is int and type(solved) is int and 0 <= solved <= total > 0:
                result[name] = (Fraction(total - solved, total), total - solved, total)
        return result
    except (AttributeError, KeyError, TypeError):
        return {}


def _fallback(previous_report, train, last=None, unresponsive=frozenset()):
    deficits = _deficits(previous_report, train)
    note = ""
    # Owner 23.11.2026 (5b): domains without own progress yield the focus,
    # unless no other domain has a deficit.
    skipped = sorted(d for d in unresponsive if d in deficits and deficits[d][0] > 0)
    rest = {d: v for d, v in deficits.items() if d not in unresponsive}
    if skipped and any(v[0] > 0 for v in rest.values()):
        deficits, note = rest, (
            "; ohne eigenen Fortschritt in den letzten 3 Schwerpunktrunden übersprungen: "
            + ", ".join(skipped))
    if deficits:
        worst = max(d[0] for d in deficits.values())
        if worst == 0:
            return None, "Kein Schwerpunkt: alle lösbaren Prüfaufgaben der letzten Prüfung gelöst"
        tied = [d for d in sorted(deficits) if deficits[d][0] == worst]
        # Equal deficits rotate, starting after the previous round's focus.
        focus = next((d for d in tied if last is not None and d > last), tied[0])
        _, missed, total = deficits[focus]
        return focus, (
            "Kein offener Lernwunsch mit Lerndaten; größter Rückstand bei lösbaren "
            f"Prüfaufgaben der letzten Prüfung ({missed} von {total} falsch): {focus}{note}"
        )
    domains = previous_report
    for field in ("candidate", "domains"):  # tolerate truncated or foreign reports
        domains = domains.get(field) if isinstance(domains, dict) else None
    domains = domains if isinstance(domains, dict) else {}
    scored = sorted(
        d
        for d, m in domains.items()
        if d in train and isinstance(m, dict) and _number(m.get("nll"), -math.inf)
    )
    if not scored:
        return None, "Kein Schwerpunkt: keine verwertbare frühere Prüfung"
    focus = max(scored, key=lambda d: domains[d]["nll"])
    return focus, (
        "Kein offener Lernwunsch mit Lerndaten; schwächstes Fach der letzten "
        "Prüfung (höchste Validierungs-NLL): " + focus
    )


def _choose(data, graph, previous_report, train, last=None, unresponsive=frozenset()):
    skipped = []
    for item in data["wishes"]:
        if item["status"] == "mastered":
            continue
        name = item["name"]
        chain = [p for p in order(graph, name) if not _mastered(data, p)]
        ready = [p for p in chain if p in train]
        skipped += [p for p in chain if p not in train and p not in skipped]
        note = (
            "; ohne Lerndaten übersprungen: " + ", ".join(skipped) if skipped else ""
        )
        rounds = data["schedule"]["prerequisite_rounds"]
        interleave = data["thresholds"]["interleave"]
        if ready:
            if interleave and rounds >= interleave and name in train:
                return name, "interleave", name, (
                    f"Lernwunsch {name}: Zwischenrunde nach {rounds} "
                    f"Voraussetzungsrunden{note}"
                )
            return ready[0], "prerequisite", name, (
                f"Voraussetzung für {name}: {ready[0]} unter Schwelle{note}"
            )
        if name in train:
            return name, "wish", name, f"Lernwunsch {name}{note}"
        if name not in skipped:
            skipped.append(name)
    focus, reason = _fallback(previous_report, train, last, unresponsive)
    if skipped:
        reason += "; ohne Lerndaten übersprungen: " + ", ".join(skipped)
    return focus, "fallback" if focus else "none", None, reason


def next_focus(home, state, previous_report, train_domains, default_path=None,
               unresponsive=frozenset()):
    """Return (focus, reason). focus is always in train_domains or None.

    Deterministic for the same topics.json and inputs; the choice is recorded as
    pending so observe() can advance the interleave cadence after the round.
    """
    train = {d for d in train_domains if valid_name(d)}
    rounds = state.get("rounds") if isinstance(state, dict) else None
    last = rounds[-1].get("focus_domain") if rounds and isinstance(rounds[-1], dict) else None
    with _locked(home) as path:
        data = _load(path)
        focus, kind, wished, reason = _choose(
            data,
            _merged(data, default_path),
            previous_report,
            train,
            last if isinstance(last, str) else None,
            unresponsive,
        )
        pending = {
            "focus": focus,
            "kind": kind,
            "wish": wished,
            "round": len(rounds) if isinstance(rounds, list) else None,
            "reason": reason,
        }
        if data["schedule"]["pending"] != pending:
            data["schedule"]["pending"] = pending
            _save(path, data)
    return focus, reason


def _validation_domains(metrics):
    """Accept a domain map or a report; never use sealed or audit numbers."""
    if not isinstance(metrics, dict):
        raise ValueError("Ungültige Fachmetriken")
    if isinstance(metrics.get("evaluations"), dict):
        metrics = metrics["evaluations"]
    if isinstance(metrics.get("candidate"), dict):
        metrics = metrics["candidate"]
    if isinstance(metrics.get("validation"), dict):
        metrics = metrics["validation"]
    elif "sealed" in metrics or "audit" in metrics:
        raise ValueError("Themenfortschritt nutzt nur Validierungsmetriken")
    if isinstance(metrics.get("domains"), dict):
        metrics = metrics["domains"]
    return metrics


def observe(home, record, domain_metrics):
    """Update per-domain progress and streaks after a finished round.

    Repeating the same record (e.g. after a restart) changes nothing.
    """
    domains = _validation_domains(domain_metrics)
    if not isinstance(record, dict):
        raise ValueError("Ungültiger Rundendatensatz")
    identity = record.get("report_sha256")
    identity = identity if isinstance(identity, str) else digest(record)
    newly = []
    with _locked(home) as path:
        data = _load(path)
        schedule = data["schedule"]
        if schedule["observed"] == identity:
            return {"progress": data["progress"], "mastered": [], "repeated": True}
        t = data["thresholds"]
        for name in sorted(domains):
            m = domains[name]
            if (
                not valid_name(name)
                or not isinstance(m, dict)
                or type(m.get("examples")) is not int
                or m["examples"] < 0
                or not _number(m.get("exact"), 0.0, max(0, m.get("examples", 0)))
            ):
                continue
            if name not in data["progress"] and len(data["progress"]) >= MAX_NODES:
                continue
            item = data["progress"].setdefault(
                name,
                {"rounds": 0, "streak": 0, "last_examples": 0, "last_exact_ratio": 0.0, "last_nll": None},
            )
            ratio = m["exact"] / m["examples"] if m["examples"] else 0.0
            nll = m.get("nll")
            item.update(
                rounds=item["rounds"] + 1,
                last_examples=m["examples"],
                last_exact_ratio=float(ratio),
                last_nll=float(nll) if _number(nll, -math.inf) else None,
                streak=item["streak"] + 1
                if m["examples"] >= t["min_examples"] and ratio >= t["exact_ratio"]
                else 0,
            )
        pending = schedule["pending"]
        if pending and pending["focus"] == record.get("focus_domain"):
            schedule["prerequisite_rounds"] = (
                schedule["prerequisite_rounds"] + 1
                if pending["kind"] == "prerequisite"
                else 0
            )
        schedule.update(pending=None, observed=identity)
        stamp = now()
        for item in data["wishes"]:
            if item["status"] == "open" and _mastered(data, item["name"]):
                item.update(status="mastered", mastered_at=stamp)
                newly.append(item["name"])
        _save(path, data)
        return {"progress": data["progress"], "mastered": newly, "repeated": False}

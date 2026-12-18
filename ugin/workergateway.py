"""Coordinator for USB-stick workers on the owner's main PC.

Each stick is created here by the owner (that creation is its one-time
approval) and gets its own revocable credential. Sticks announce their host,
receive bounded training jobs, stream checkpoints and metric curves while they
work, and a vanished stick's job continues from the last upload on the next
worker. Results are checkpoints only: every evaluation and acceptance decision
stays on the main PC. Sticks get no other authority.
"""

import argparse
import html
import json
import os
import re
import shutil
import stat
import sys
import time
from pathlib import Path

from .modelnet import Queue

STICK_LEASE_SECONDS = 30
ONLINE_SECONDS = 90
# A stick that holds a job but uploads nothing new for this long is passed
# over: the main PC withdraws the job and continues it itself.
STALL_SECONDS = 120
PROJECT = Path(__file__).resolve().parent.parent


def gateway_home(base):
    return Path(base) / "sticks"


def queue(base):
    return Queue(gateway_home(base), lease_seconds=STICK_LEASE_SECONDS)


def create_stick(base, name):
    """Owner-only: register a stick; returns its private credential."""
    q = queue(base)
    folder = gateway_home(base) / "issued"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = folder / f"{name}.json"
    if path.exists() or (q.root / "credentials" / f"{name}.json").exists():
        raise ValueError("A stick with this name already exists")
    q.add_worker(name, path)
    try:
        return json.loads(path.read_text())
    finally:  # the plaintext token lives only on the stick; here only its hash
        path.unlink()


def revoke_stick(base, name):
    """Credential moved aside (kept for the record); its running job is requeued."""
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("Invalid stick name")
    q = queue(base)
    record = q.root / "credentials" / f"{name}.json"
    if not record.exists():
        raise ValueError("Unknown or already revoked stick")
    revoked = q.root / "revoked"
    revoked.mkdir(mode=0o700, exist_ok=True)
    os.replace(record, revoked / f"{name}-{time.time_ns()}.json")
    with q.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "UPDATE jobs SET state='queued',worker=NULL,lease=NULL,deadline=0 "
            "WHERE state='leased' AND worker=?",
            (name,),
        )
        # Nothing this stick delivered is used any more, nor anything built
        # on it: every job it contributed to restarts from scratch. Running
        # holders lose their lease, results not yet taken by the owner and
        # all uploads and curves of those jobs are dropped.
        jobs = [r[0] for r in db.execute(
            "SELECT job FROM job_contributors WHERE worker=? UNION "
            "SELECT job FROM job_progress WHERE worker=? UNION "
            "SELECT id FROM jobs WHERE worker=? AND state='completed'", (name, name, name))]
        results, progress = [], []
        for job in jobs:
            state, result = db.execute(
                "SELECT state,result FROM jobs WHERE id=?", (job,)).fetchone()
            if state == "completed" and result:
                results.append(result)
                db.execute("UPDATE jobs SET state='failed',result=NULL WHERE id=?", (job,))
            elif state == "leased":
                db.execute("UPDATE jobs SET state='queued',worker=NULL,lease=NULL,deadline=0 "
                           "WHERE id=?", (job,))
            progress += [r[0] for r in db.execute(
                "SELECT file FROM job_progress WHERE job=?", (job,))]
            for table in ("job_progress", "job_metrics", "job_contributors"):
                db.execute(f"DELETE FROM {table} WHERE job=?", (job,))
    for result in results:
        (q.root / "results" / result).unlink(missing_ok=True)
    for file in progress:
        (q.root / "results" / "partial" / file).unlink(missing_ok=True)
    return {"revoked": name, "discarded_results": len(results),
            "discarded_uploads": len(progress)}


def upload_limit(spec):
    """Bytes a checkpoint of this job may have: fp32 weights and two Adam
    moments with room to spare, plus RNG and history overhead."""
    from .modeltypes import configuration

    return configuration(spec["config"]).parameters() * 4 * 4 + 64 * 1024**2


def validate_progress(path, spec, step, isolated=True):
    """Reject uploads that are not a checkpoint of exactly this job.

    The archive is checked before loading: only stored (uncompressed)
    entries within the job's size bound, so a small upload cannot expand in
    memory. Then architecture (keys and shapes), settings, data, step and
    finiteness must match the job. The upload comes from a foreign PC, so it
    is opened only in a sandboxed child without network or write access
    (decision 16), never in this network-facing process."""
    import zipfile

    import torch

    from .modeltypes import build_model, configuration
    from .trainsettings import checkpoint_settings

    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError("Progress checkpoint is not a checkpoint archive") from exc
    if (
        any(e.compress_type != zipfile.ZIP_STORED for e in entries)
        or sum(e.file_size for e in entries) > upload_limit(spec)
    ):
        raise ValueError("Compressed or oversized checkpoint archive")
    if isolated:
        return _check_isolated(path, spec, step)
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # truncated, foreign or malicious file
        raise ValueError("Unreadable progress checkpoint") from exc
    expected = checkpoint_settings(spec.get("training_settings"), spec["batch"],
                                   spec["accumulate"])
    optimizer = state.get("optimizer") if isinstance(state, dict) else None
    if (
        not isinstance(state, dict)
        or state.get("schema") not in (1, 2)
        or not isinstance(state.get("model"), dict)
        or state.get("step") != step
        or state.get("config") != spec["config"]
        or state.get("data_sha256") != spec["data_sha256"]
        or state.get("settings") != expected
        or not isinstance(optimizer, dict)
        or not isinstance(optimizer.get("state"), dict)
        or not isinstance(optimizer.get("param_groups"), list)
    ):
        raise ValueError("Progress checkpoint does not belong to this job")
    with torch.device("meta"):
        reference = build_model(configuration(spec["config"])).state_dict()
    model = state["model"]
    if set(model) != set(reference) or any(
        not isinstance(model[k], torch.Tensor) or model[k].shape != reference[k].shape
        for k in reference
    ):
        raise ValueError("Progress checkpoint has another architecture")
    tensors = list(model.values()) + [
        t for values in optimizer["state"].values() if isinstance(values, dict)
        for t in values.values() if isinstance(t, torch.Tensor)]
    for tensor in tensors:
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError("Nonfinite progress checkpoint")


def _check_isolated(path, spec, step):
    import subprocess
    import tempfile

    from .resourcechild import sandbox_prefix

    path = Path(path).resolve()
    with tempfile.TemporaryDirectory(prefix="ugin-check-") as scratch:
        done = subprocess.run(
            sandbox_prefix(scratch, str(path.parent))
            + [sys.executable, "-m", "ugin.workergateway", "check-progress",
               str(path), str(step)],
            input=json.dumps(spec), capture_output=True, text=True, timeout=600,
            cwd=PROJECT,
        )
    if done.returncode == 3:  # the checkpoint itself is wrong
        raise ValueError(done.stdout.strip()[-300:] or "Invalid progress checkpoint")
    if done.returncode:
        raise RuntimeError("Checkpoint check failed: " + done.stderr.strip()[-300:])


def online(base, seconds=ONLINE_SECONDS):
    if not gateway_home(base).exists():
        return []
    return [h for h in queue(base).overview(seconds)["hosts"] if h["online"]]


class StickPool:
    """Lends independent training runs of a self-improvement cycle to online
    sticks while the main PC trains the others.

    Jobs are submitted in reverse order, so sticks start at the end of the
    list while the main PC works from the front. When the main PC reaches a
    run, it takes a finished stick result, waits for a stick that still holds
    its lease, or withdraws the job and trains it itself, continuing from the
    last streamed checkpoint. Sticks only train: evaluation, selection and
    acceptance stay here, and the confirmation runs are never offered.
    The job id is stored in the run folder, so a restarted cycle finds it.
    """

    def __init__(self, base, poll=2.0, sleep=time.sleep):
        self.base = Path(base)
        self.queue = queue(base)
        self.poll, self.sleep = poll, sleep

    @classmethod
    def online(cls, base):
        """A pool when at least one stick is announced; otherwise None."""
        return cls(base) if base and online(base) else None

    def offer(self, folder, data, config, steps, batch, accumulate, settings):
        folder = Path(folder)
        marker = folder / "remote-job.json"
        if (
            marker.exists()
            or (folder / "result.json").exists()
            or (folder / "run" / f"step-{steps:09d}.pt").exists()  # trained here already
        ):
            return None
        folder.mkdir(parents=True, exist_ok=True)
        # Unclaimable until the marker exists: a crash in between leaves no job
        # running on a friend's PC that nobody would collect or withdraw.
        job = self.queue.submit(data, config, steps, batch, accumulate,
                                training_settings=settings, publish=False)
        # Which run folder owns the job, kept where the sandboxed run cannot
        # write: a rewritten marker can never point at another run's job.
        from .common import atomic_write

        owners = self.queue.root / "owners"
        owners.mkdir(mode=0o700, exist_ok=True)
        atomic_write(owners / job, str(folder.resolve()).encode())
        write_marker(folder, {"job": job, "offered": time.time()})
        # A running cycle offers work: the owner's go after an emergency stop.
        atomic_write(self.queue.home / "request.json", b'{"desired":"run"}\n')
        self.queue.publish(job)
        return job

    def _state(self, job):
        with self.queue.connect() as db:
            return db.execute(
                "SELECT state,worker,result,deadline FROM jobs WHERE id=?", (job,)
            ).fetchone()

    def collect(self, folder, check=lambda: None, clock=time.monotonic):
        """None: train here from scratch. {"result": ...}: a stick finished.
        {"resume": ...}: train here, continuing from the stick's last upload.
        Files are copied into ``folder``; the gateway's copies are dropped.
        ``check`` raises to abort the wait (owner stop, cycle budget)."""
        folder = Path(folder)
        record = read_marker(folder)
        if record is None or record.get("consumed") or record.get("abandoned"):
            return None
        job = record["job"]
        if not self._owns(folder, job) or self._state(job) is None:
            # not this run's job, gateway reset or another one: nothing to take
            write_marker(folder, record | {"consumed": time.time(), "unknown": True})
            return None
        seen, since = None, clock()
        try:
            while True:
                state, worker, result, deadline = self._state(job)
                if state == "completed" and result:
                    copy = folder / "stick-result.pt"
                    try:
                        _copy_in(self.queue.root / "results" / result, copy)
                    except FileNotFoundError:
                        break  # result file gone: continue like a lost stick
                    answer = {"result": copy, "metrics": self.queue.metrics(job),
                              "worker": worker, "job": job}
                    self._consumed(folder, job)
                    return answer
                if state == "leased" and deadline > time.time():
                    partial = self.queue.partial(job)
                    step = partial["step"] if partial else None
                    if step != seen:
                        seen, since = step, clock()
                    elif clock() - since > STALL_SECONDS:
                        break  # holds the job but delivers nothing new
                    check()  # a stick is working on it: wait
                    self.sleep(self.poll)
                    continue
                break  # unclaimed, handed back, pulled stick, failed or cancelled
        except BaseException:
            self.withdraw(folder)
            raise
        self.withdraw(folder)
        answer = None
        for _ in range(2):  # an upload committed just before the withdrawal wins
            partial = self.queue.partial(job)
            if not partial:
                break
            copy = folder / f"stick-step-{partial['step']:09d}.pt"
            try:
                _copy_in(partial["path"], copy)
            except FileNotFoundError:
                continue
            answer = {"resume": copy, "step": partial["step"], "worker": worker, "job": job,
                      "metrics": [m for m in self.queue.metrics(job)
                                  if m["step"] <= partial["step"]]}
            break
        self._consumed(folder, job)
        return answer

    def _consumed(self, folder, job):
        write_marker(folder, read_marker(folder) | {"consumed": time.time()})
        self.queue.purge(job)
        (self.queue.root / "owners" / job).unlink(missing_ok=True)

    def _owns(self, folder, job):
        try:
            owner = (self.queue.root / "owners" / job).read_text()
        except OSError:
            return False
        return owner == str(Path(folder).resolve())

    def withdraw(self, folder):
        """Cancel the job of ``folder``; a running stick learns it at its next renewal."""
        record = read_marker(folder)
        if record and "job" in record:
            if not self._owns(folder, record["job"]) or self._state(record["job"]) is None:
                # not this run's job, or unknown here: nothing runs
                write_marker(folder, record | {"consumed": time.time(), "unknown": True})
                return
            self.queue.control(record["job"], "stop")


def read_marker(folder):
    """The run's stick job record (None if there is none). A torn or foreign
    file counts as used up, so it can never block a cycle."""
    # The run folder is writable by its sandboxed trainer: no links, no
    # devices or pipes, bounded size.
    try:
        descriptor = os.open(Path(folder) / "remote-job.json",
                             os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError:
        return {"consumed": True, "unreadable": True}
    try:
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("not a regular file")
            record = json.loads(stream.read(4096))
    except (OSError, ValueError):
        return {"consumed": True, "unreadable": True}
    if not isinstance(record, dict) or not re.fullmatch(r"[0-9a-f]{32}", str(record.get("job"))):
        return {"consumed": True, "unreadable": True}
    return record


def _copy_in(source, target):
    """Copy to a fresh name, then rename over ``target``: a link planted at
    ``target`` by a sandboxed run is replaced, never followed."""
    import tempfile

    fd, temporary = tempfile.mkstemp(dir=Path(target).parent)
    try:
        with os.fdopen(fd, "wb") as destination, open(source, "rb") as origin:
            shutil.copyfileobj(origin, destination)
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def write_marker(folder, record):
    from .common import atomic_write

    atomic_write(Path(folder) / "remote-job.json", json.dumps(record).encode())


def abandon(folder):
    """A stick-delivered result or resume point failed here: never use it again."""
    record = read_marker(folder)
    if record is not None:
        write_marker(folder, record | {"abandoned": True})


class StickPanel:
    """Portal view: online sticks, their hosts, jobs; revoke with fresh code."""

    def __init__(self, base):
        self.base = Path(base)

    def overview(self):
        if not gateway_home(self.base).exists():
            return {"hosts": [], "jobs": []}
        return queue(self.base).overview(ONLINE_SECONDS)

    @staticmethod
    def _host(info):
        def number(key):
            value = info.get(key)
            return value if type(value) is int else 0

        text = (f"{info.get('system')} {info.get('machine')}, {number('cpus')} Kerne, "
                f"{round(number('ram_bytes') / 1024**3, 1)} GB, {info.get('gpu') or 'keine GPU'}")
        return html.escape(text)

    def render(self, csrf):
        data = self.overview()
        rows = "".join(
            f"<tr><td>{html.escape(h['worker'])}</td><td>{'online' if h['online'] else 'offline'}"
            f" ({h['seen_seconds_ago']} s)</td><td>{self._host(h['info'])}</td></tr>"
            for h in data["hosts"])
        jobs = "".join(
            f"<tr><td>{j['job'][:8]}</td><td>{html.escape(j['state'])}</td>"
            f"<td>{html.escape(str(j['worker'] or '–'))}</td>"
            f"<td>{j['progress_step'] or 0}/{j['steps']}</td></tr>" for j in data["jobs"][:20])
        revoke = (
            f'<form method="post" action="/workers/revoke"><input type="hidden" name="csrf" value="{html.escape(csrf)}">'
            '<p><input name="stick" placeholder="Stick-Name" required></p>'
            '<p><input name="code" inputmode="numeric" placeholder="aktueller Authenticator-Code" required></p>'
            '<p><button>Stick sperren</button></p></form>')
        return (f"<div class=card><h2>Sticks</h2><table>{rows or '<tr><td class=muted>noch keiner angemeldet</td></tr>'}</table></div>"
                f"<div class=card><h2>Aufträge</h2><table>{jobs or '<tr><td class=muted>keine</td></tr>'}</table></div>"
                f"<div class=card><h2>Sperren</h2>{revoke}</div>")

    def action(self, path, data, portal, ip):
        from .common import Denied

        if path != "/workers/revoke":
            raise Denied("Unbekannte Aktion.")
        if not portal.step_up(data.get("code", ""), ip):
            portal.audit("stick_revoke_denied", ip)
            raise Denied("Authenticator-Code ungültig.")
        try:
            revoke_stick(self.base, data.get("stick", ""))
        except ValueError as exc:
            raise Denied(str(exc)) from exc
        portal.audit("stick_revoked", ip, stick=data.get("stick"))


def attach_portal(portal, base):
    portal.sticks = StickPanel(base)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--home", help="UGIN data folder (default UGIN_HOME or UGINDATA)")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8444)
    sub.add_parser("status")
    p = sub.add_parser("revoke")
    p.add_argument("--name", required=True)
    p = sub.add_parser("check-progress")  # internal: runs inside the sandbox
    p.add_argument("path")
    p.add_argument("step", type=int)
    args = parser.parse_args()
    if args.command == "check-progress":
        try:
            validate_progress(args.path, json.loads(sys.stdin.read()), args.step,
                              isolated=False)
        except ValueError as exc:
            print(exc)
            raise SystemExit(3) from None
        return
    base = Path(args.home or os.environ.get("UGIN_HOME") or PROJECT / "UGINDATA")
    if args.command == "status":
        print(json.dumps(StickPanel(base).overview(), indent=2, ensure_ascii=False))
        return
    if args.command == "revoke":
        print(json.dumps(revoke_stick(base, args.name)))
        return
    from .modelnet import make_server, trainer_fingerprint
    from .webportal import make_certificate, portal_home

    cert, key = make_certificate(portal_home(base))
    server = make_server(queue(base), args.host, args.port, str(cert), str(key),
                         validate_progress=validate_progress, upload_limit=upload_limit,
                         trainer=trainer_fingerprint, max_per_client=8)
    print(f"UGIN-Stick-Gateway: https://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

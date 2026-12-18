"""Decrease or resume the scope of one existing owner's worker permission.

No operation creates a job, changes a manifest, grants approval or revives a
cancelled task. A stop during approval execution is durably handed to execute.
After an interrupted execution a stop reaches the exactly bound queue job.
"""

import json

from .common import Denied, atomic_write, canonical
from .dispatch_staging import identifier


def _path(service, request):
    folder = service.root / "usd" / "dispatch-controls"
    if not folder.exists():
        folder.mkdir(mode=0o700)
    service.private_staging.trusted(folder, private=True)
    return folder / (request + ".json")


APPROVED_FIELDS = (
    "config",
    "steps",
    "batch",
    "accumulate",
    "data_sha256",
    "initialize_sha256",
    "training_settings",
)


def _matches(spec, approved):
    return spec.get("allowed_worker") == approved["worker"] and all(
        canonical(spec.get(name)) == canonical(approved.get(name))
        for name in APPROVED_FIELDS
    )


def _queue(service, request, approved):
    """Return the one job durably bound to request; receipt and binding agree."""
    from .modelnet import Queue

    queue = Queue(service.root / "usd" / "distributed")
    bound = queue.job_for_request(request)
    path = service.root / "usd" / "dispatch-receipts" / (request + ".json")
    if path.exists():
        receipt = service.private_staging.read(path)
        job = identifier(receipt["job"])
        if receipt["worker"] != approved["worker"]:
            raise Denied("Worker control recipient differs from the approval")
        if bound is not None and bound != job:
            raise Denied("Dispatch receipt and queue binding differ")
    elif bound is not None:
        job = identifier(bound)
    else:
        raise Denied("Approved worker job missing")
    with queue.connect() as db:
        row = db.execute("SELECT spec FROM jobs WHERE id=?", (job,)).fetchone()
    if not row:
        raise Denied("Approved worker job missing")
    spec = json.loads(row[0])
    if spec.get("allowed_worker") != approved["worker"]:
        raise Denied("Worker control recipient differs from the approval")
    if not _matches(spec, approved):
        raise Denied("Worker control job differs from approved inputs")
    return queue, job


def recover_stop(service, request, row):
    """Stop for a closed request whose execution outcome may be uncertain.

    Only the job bound to exactly this request is affected. Without a binding
    or receipt no job was inserted by the current code; a live unbound job
    matching the approval (legacy) is reported for inspection, never touched.
    """
    from .modelnet import Queue

    approved = json.loads(row["params"])["manifest"]
    queue = Queue(service.root / "usd" / "distributed")
    receipt = service.root / "usd" / "dispatch-receipts" / (request + ".json")
    if queue.job_for_request(request) is not None or receipt.exists():
        queue, job = _queue(service, request, approved)
        result = queue.control(job, "stop")
        service.approvals.audit(request, row["owner"], "worker_control_stop_recovered")
        return {
            "status": "controlled",
            "approval_status": row["status"],
            "request": request,
            **result,
        }
    if any(_matches(spec, approved) for _, spec in queue.unbound_jobs()):
        return {
            "status": "requires_inspection",
            "approval_status": row["status"],
            "desired": "stop",
            "request": request,
        }
    return {
        "status": row["status"],
        "desired": "stop",
        "request": request,
        "state": "never_published",
    }


def apply_pending(service, request):
    """Caller holds approvals.lock after the immutable dispatch receipt commit."""
    path = _path(service, request)
    if not path.exists():
        return None
    control = service.private_staging.read(path)
    row = service.approvals.row(request)
    if (
        row["action"] != "training.dispatch"
        or control["request"] != request
        or control["owner"] not in (row["owner"], service.admin_uid)
        or control["desired"] not in ("run", "pause", "stop")
    ):
        raise Denied("Stored worker control provenance differs")
    queue, job = _queue(service, request, json.loads(row["params"])["manifest"])
    result = queue.control(job, control["desired"])
    service.approvals.audit(
        request, control["owner"], "worker_control_" + control["desired"]
    )
    return result


def handle(service, uid, params):
    if (
        not isinstance(params, dict)
        or set(params) != {"request", "desired"}
        or params["desired"] not in ("run", "pause", "stop")
    ):
        raise Denied("Exact worker request and run/pause/stop command required")
    request = identifier(params["request"])
    desired = params["desired"]
    with service.approvals.lock:
        row = service.approvals.row(request)
        if (
            uid not in (row["owner"], service.admin_uid)
            or row["action"] != "training.dispatch"
        ):
            raise Denied("Worker control requires ownership of this training request")
        if row["status"] in ("pending", "challenged"):
            if desired == "stop":
                service.approvals.reject(request, uid)
                return {"status": "abgelehnt", "desired": "stop", "request": request}
        elif row["status"] not in ("executing", "ausgeführt"):
            if desired == "stop":
                return recover_stop(service, request, row)
            raise Denied("Closed training request cannot be resumed")
        path = _path(service, request)
        atomic_write(
            path, canonical({"request": request, "owner": uid, "desired": desired})
        )
        receipt = service.root / "usd" / "dispatch-receipts" / (request + ".json")
        if receipt.exists():
            result = apply_pending(service, request)
            return dict(result, request=request, status="controlled")
        return {
            "request": request,
            "desired": desired,
            "status": "awaiting_dispatch_commit",
        }

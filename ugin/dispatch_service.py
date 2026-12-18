"""Protected USD extension: approval of one immutable job to one registered worker.

Not in the model-editable module list. Inherits USD identity, expiry, code,
replay protection and integrity checks without replacing those mechanisms.
"""

import argparse
import json
import re
import shutil
import uuid
from pathlib import Path

from .common import Denied, atomic_write, canonical, rpc
from .modeldata import file_digest
from .security import USD
from .trainsettings import checkpoint_settings, validate


def stage(
    config_root,
    data,
    model_config,
    worker,
    steps,
    initializer=None,
    *,
    batch=2,
    accumulate=1,
    training_settings=None,
):
    checkpoint_settings(training_settings, batch, accumulate)
    if training_settings is not None:
        training_settings = validate(training_settings)
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", worker)
        or type(steps) is not int
        or not 1 <= steps <= 100000
    ):
        raise ValueError("Invalid worker or step budget")
    from .modeltypes import configuration

    config = json.loads(Path(model_config).read_text())
    configuration(config).validate()
    job = uuid.uuid4().hex
    folder = Path(config_root) / "dispatch" / job
    folder.mkdir(parents=True)
    shutil.copyfile(data, folder / "data.sqlite")
    value = {
        "worker": worker,
        "config": config,
        "steps": steps,
        "batch": batch,
        "accumulate": accumulate,
        "data_sha256": file_digest(folder / "data.sqlite"),
        "data_bytes": (folder / "data.sqlite").stat().st_size,
        "initialize_sha256": None,
        "initialize_bytes": 0,
    }
    if training_settings is not None:
        value["training_settings"] = training_settings
    if initializer:
        shutil.copyfile(initializer, folder / "initialize.npz")
        value.update(
            initialize_sha256=file_digest(folder / "initialize.npz"),
            initialize_bytes=(folder / "initialize.npz").stat().st_size,
        )
    (folder / "manifest.json").write_bytes(canonical(value))
    return {"job": job, "manifest": value}


class DispatchUSD(USD):
    def __init__(
        self,
        root,
        config,
        brain_uid,
        admin_uid,
        suu_socket,
        production=False,
        owner_uid=None,
        installation=None,
    ):
        Path(root).mkdir(parents=True, exist_ok=True, mode=0o700)
        super().__init__(
            root,
            config,
            brain_uid,
            admin_uid,
            suu_socket,
            production,
            owner_uid,
            installation=installation or Path(__file__).resolve().parent.parent,
        )
        from .dispatch_staging import Results, Staging

        self.private_staging = Staging(root, production, admin_uid)
        self.private_results = Results(self)

    def _handle(self, uid, msg):
        from .dispatch_staging import RESULT_OPERATIONS, STAGE_OPERATIONS

        if msg["op"] in STAGE_OPERATIONS | RESULT_OPERATIONS | {
            "datasets.check",
            "training.control",
        }:
            # Reuse the inherited peer, replay and rate checks with the same ID.
            super()._handle(uid, dict(msg, op="health", params={}))
            if uid not in (self.brain_uid, self.admin_uid):
                raise Denied("Private staging requires brain or administrator identity")
            if (
                msg["op"] == "training.control"
                and isinstance(msg["params"], dict)
                and msg["params"].get("desired") in ("pause", "stop")
            ):
                from .dispatch_control import handle

                # Authenticated withdrawal of existing authority remains possible
                # when integrity has failed. It can never create or revive a job.
                return handle(self, uid, msg["params"])
            if not self.healthy().get("integrity"):
                raise Denied("Independent integrity required for staging")
            if msg["op"] == "training.control":
                from .dispatch_control import handle

                return handle(self, uid, msg["params"])
            if msg["op"] == "datasets.check":
                params = msg["params"]
                if not isinstance(params, dict) or set(params) != {"ids"}:
                    raise Denied("Exact dataset check fields required")
                identities = params["ids"]
                if (
                    not isinstance(identities, list)
                    or not 1 <= len(identities) <= 256
                    or any(
                        not isinstance(item, str)
                        or not re.fullmatch(r"[0-9a-f]{32}", item)
                        for item in identities
                    )
                    or len(set(identities)) != len(identities)
                ):
                    raise Denied("Provide 1..256 distinct dataset identifiers")
                datasets = []
                for item in identities:
                    dataset = self.dataset(item)
                    if dataset["id"] != item or dataset["status"] not in {
                        "active",
                        "revoked",
                    }:
                        raise Denied("Dataset identity/status changed")
                    datasets.append(
                        {
                            "id": item,
                            "status": dataset["status"],
                            "digest": dataset["approval"]["digest"],
                        }
                    )
                return {"datasets": datasets}
            if msg["op"] == "training.stage.abort":
                from .dispatch_staging import identifier

                params = msg["params"]
                if not isinstance(params, dict) or set(params) != {"job"}:
                    raise Denied("Exact staging abort fields required")
                job = identifier(params["job"])
                with self.approvals.lock:
                    active = self.approvals.db.execute(
                        "SELECT 1 FROM requests WHERE action='training.dispatch' AND json_extract(params,'$.job')=? AND status IN ('pending','challenged','executing') LIMIT 1",
                        (job,),
                    ).fetchone()
                    if active:
                        raise Denied("A live dispatch approval still references this staging")
                    return self.private_staging.handle(uid, msg["op"], params)
            if msg["op"] == "training.stage.begin" and isinstance(msg["params"], dict):
                job = msg["params"].get("job")
                if (
                    isinstance(job, str)
                    and re.fullmatch(r"[0-9a-f]{32}", job)
                    and (self.config / "dispatch" / job).exists()
                ):
                    raise Denied("Staging ID conflicts with owner-prepared job")
                if isinstance(job, str) and re.fullmatch(r"[0-9a-f]{32}", job):
                    with self.approvals.lock:
                        used = self.approvals.db.execute(
                            "SELECT 1 FROM requests WHERE action='training.dispatch' AND json_extract(params,'$.job')=? LIMIT 1",
                            (job,),
                        ).fetchone()
                    if used:
                        raise Denied(
                            "Staging ID is already bound to an immutable dispatch request"
                        )
            if msg["op"] in RESULT_OPERATIONS:
                return self.private_results.handle(uid, msg["op"], msg["params"])
            return self.private_staging.handle(uid, msg["op"], msg["params"])
        # The inherited handler performs identity, replay and request ownership
        # checks first. Never expose a receipt through an alternative auth path.
        result = super()._handle(uid, msg)
        if msg["op"] != "request.status" or result["status"] != "ausgeführt":
            return result
        rid = msg["params"]["request"]
        row = self.approvals.row(rid)
        if row["action"] != "training.dispatch":
            return result
        if not isinstance(rid, str) or not re.fullmatch(r"[0-9a-f]{32}", rid):
            raise Denied("Invalid dispatch receipt identifier")
        path = self.root / "usd" / "dispatch-receipts" / (rid + ".json")
        if not path.is_file():
            raise Denied("Missing dispatch receipt; administrator inspection required")
        receipt = json.loads(path.read_text())
        from .modelnet import Queue

        queue = Queue(self.root / "usd" / "distributed")
        with queue.connect() as db:
            job = db.execute(
                "SELECT state,spec FROM jobs WHERE id=?", (receipt["job"],)
            ).fetchone()
        if not job:
            raise Denied("Missing approved job; administrator inspection required")
        spec = json.loads(job[1])
        if spec["allowed_worker"] != receipt["worker"]:
            raise Denied("Dispatch receipt recipient mismatch")
        result["dispatch"] = {
            "job": receipt["job"],
            "worker": receipt["worker"],
            "state": job[0],
            "result_requires_assessment": True,
        }
        return result

    def dispatch_inputs(self, params):
        if (
            not isinstance(params, dict)
            or set(params) != {"job", "manifest"}
            or not isinstance(params["job"], str)
            or not re.fullmatch(r"[0-9a-f]{32}", params["job"])
        ):
            raise Denied("Concrete staged training job required")
        folder = self.config / "dispatch" / params["job"]
        if self.private_staging.exists(params["job"]):
            if folder.exists() or folder.is_symlink():
                raise Denied("Ambiguous private/owner training job")
            folder, _ = self.private_staging.finalized(params["job"])
        manifest = folder / "manifest.json"
        paths = [manifest, folder / "data.sqlite"]
        for path in paths:
            self.trusted_dispatch_path(path)
        if manifest.stat().st_size > 10000:
            raise Denied("Oversized training manifest")
        stored = json.loads(manifest.read_text())
        fields = {
            "worker",
            "config",
            "steps",
            "batch",
            "accumulate",
            "data_sha256",
            "data_bytes",
            "initialize_sha256",
            "initialize_bytes",
        }
        if set(stored) not in (fields, fields | {"training_settings"}) or canonical(
            stored
        ) != canonical(params["manifest"]):
            raise Denied("Training job differs from displayed approval")
        if not isinstance(stored["worker"], str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,64}", stored["worker"]
        ):
            raise Denied("Invalid recipient")
        for name, low, high in (
            ("steps", 1, 100000),
            ("batch", 1, 64),
            ("accumulate", 1, 1024),
        ):
            if type(stored[name]) is not int or not low <= stored[name] <= high:
                raise Denied("Invalid training budget")
        if "training_settings" in stored:
            try:
                validate(stored["training_settings"])
            except (TypeError, ValueError) as error:
                raise Denied("Invalid approved training settings") from error
        for field, name in (("data", "data.sqlite"), ("initialize", "initialize.npz")):
            if field == "initialize" and stored["initialize_sha256"] is None:
                if stored["initialize_bytes"] != 0:
                    raise Denied("Invalid initializer declaration")
                continue
            path = folder / name
            self.trusted_dispatch_path(path)
            if (
                file_digest(path) != stored[field + "_sha256"]
                or path.stat().st_size != stored[field + "_bytes"]
            ):
                raise Denied("Approved training payload changed")
        return folder, stored

    def trusted_dispatch_path(self, path):
        if Path(path).absolute().is_relative_to(self.private_staging.base):
            info = self.private_staging.trusted(path, private=True)
            import stat

            if not stat.S_ISREG(info.st_mode):
                raise Denied("Private training file required")
            return
        for item in (path, *path.parents):
            if item.is_symlink():
                raise Denied("Symlink in training approval inputs")
            if self.production:
                st = item.stat()
                if st.st_uid != 0 or st.st_mode & 0o022:
                    raise Denied(
                        "Production training inputs require root-controlled immutable staging"
                    )
        if not path.is_file():
            raise Denied("Training input missing")

    def validate_action(self, action, params):
        if action == "training.dispatch":
            self.dispatch_inputs(params)
            return
        return super().validate_action(action, params)

    def describe_action(self, action, params):
        if action == "training.dispatch":
            _, value = self.dispatch_inputs(params)
            return {
                "recipient_worker": value["worker"],
                "training_settings": checkpoint_settings(
                    value.get("training_settings"), value["batch"], value["accumulate"]
                ),
                "outgoing_bytes": value["data_bytes"] + value["initialize_bytes"],
                "effect": "Release precisely this dataset and optional weights to this registered worker. Includes all dataset splits. Result stays quarantined. No main-model activation.",
                "transport": "Existing authenticated worker connection; HTTPS required off loopback",
            }
        return super().describe_action(action, params)

    def execute(self, action, params, rid):
        if action != "training.dispatch":
            return super().execute(action, params, rid)
        self.healthy()
        folder, value = self.dispatch_inputs(params)
        from .modelnet import Queue

        queue = Queue(self.root / "usd" / "distributed")
        job = queue.submit(
            folder / "data.sqlite",
            value["config"],
            value["steps"],
            value["batch"],
            value["accumulate"],
            folder / "initialize.npz" if value["initialize_sha256"] else None,
            allowed_worker=value["worker"],
            approved_payload={
                k: value[k]
                for k in ("data_sha256", "initialize_sha256", "training_settings")
                if k in value
            },
            training_settings=value.get("training_settings"),
            request=rid,
            publish=False,
        )
        # The job is bound to rid but not claimable until the receipt exists
        # and any stored owner pause/stop has been applied (see P0.2 matrix in
        # docs/DISPATCH-RECOVERY-021.md).
        receipts = self.root / "usd" / "dispatch-receipts"
        receipts.mkdir(mode=0o700, exist_ok=True)
        receipt = receipts / (rid + ".json")
        value_receipt = {"job": job, "worker": value["worker"]}
        if receipt.exists():
            if self.private_staging.read(receipt) != value_receipt:
                raise Denied("Existing dispatch receipt differs from bound job")
        else:
            atomic_write(receipt, canonical(value_receipt))
        from .dispatch_control import apply_pending

        with self.approvals.lock:
            apply_pending(self, rid)
            queue.publish(job)
        retired = None
        if self.private_staging.exists(params["job"]):
            try:
                self.private_staging.retire(params["job"], rid)
                retired = True
            except (Denied, OSError, ValueError):
                # The approved queue and its receipt are already committed.
                # Cleanup trouble must not turn that result into an unknown job.
                retired = False
                self.approvals.audit(
                    rid, self.admin_uid, "staging_cleanup_requires_inspection"
                )
        return {
            "status": "queued_for_approved_worker",
            "job": job,
            "request": rid,
            "private_staging_retired": retired,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("stage")
    for name in ("config-root", "data", "model-config", "worker"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--initializer")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accumulate", type=int, default=1)
    p.add_argument(
        "--training-settings", help="JSON file with all five training settings"
    )
    p = sub.add_parser("request")
    for name in ("config-root", "job", "socket"):
        p.add_argument("--" + name, required=True)
    args = vars(parser.parse_args())
    if args.pop("command") == "stage":
        if args["training_settings"] is not None:
            args["training_settings"] = json.loads(
                Path(args["training_settings"]).read_text()
            )
        result = stage(**args)
    else:
        if not re.fullmatch(r"[0-9a-f]{32}", args["job"]):
            raise ValueError("Invalid staged job")
        manifest = json.loads(
            (
                Path(args["config_root"]) / "dispatch" / args["job"] / "manifest.json"
            ).read_text()
        )
        result = rpc(
            args["socket"],
            "request",
            {
                "action": "training.dispatch",
                "params": {"job": args["job"], "manifest": manifest},
            },
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

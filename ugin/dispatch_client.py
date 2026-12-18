"""Incremental bounded local transfers to the independent USD staging service.

Known job IDs, exact offsets and hashes make interrupted transfers resumable.
This is transport only: the separate one-time USD approval remains mandatory.
"""

import base64
import hashlib
import os
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .common import Denied, rpc
from .modeltypes import configuration
from .trainservice import digest, read, write
from .trainsettings import checkpoint_settings, validate

CHUNK = 32768


def prepare(
    root,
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
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    checkpoint_settings(training_settings, batch, accumulate)
    manifest = {
        "worker": worker,
        "config": asdict(configuration(read(model_config))),
        "steps": steps,
        "batch": batch,
        "accumulate": accumulate,
        "data_sha256": digest(data),
        "data_bytes": Path(data).stat().st_size,
        "initialize_sha256": digest(initializer) if initializer else None,
        "initialize_bytes": Path(initializer).stat().st_size if initializer else 0,
    }
    if training_settings is not None:
        manifest["training_settings"] = validate(training_settings)
    if not 0 < manifest["data_bytes"] + manifest["initialize_bytes"] <= 32 * 1024**2:
        raise ValueError("Automatic USD staging accepts at most 32 MiB per job")
    state: dict[str, Any] = {
        "schema": 1,
        "status": "staging",
        "phase": "begin",
        "params": {"job": uuid.uuid4().hex, "manifest": manifest},
        "files": {"data.sqlite": str(Path(data).resolve())},
        "offsets": {"data.sqlite": 0},
        "next_rpc": 0,
    }
    if initializer:
        state["files"]["initialize.npz"] = str(Path(initializer).resolve())
        state["offsets"]["initialize.npz"] = 0
    write(root / "state.json", state)
    return state


def _call(root, state, socket, op, params, transport):
    # Reserve before the call, including after crashes. At most 29 transfer
    # calls/minute leaves room under the unchanged protected 40/minute limit.
    state["next_rpc"] = time.time() + 2.1
    write(root / "state.json", state)
    try:
        return transport(socket, op, params)
    except Denied as error:
        if str(error) == "Anfragelimit erreicht.":
            state["next_rpc"] = (int(time.time() // 60) + 1) * 60 + 0.1
            write(root / "state.json", state)
            return None
        raise


def advance(root, socket, transport=rpc):
    root = Path(root)
    state = read(root / "state.json")
    if state["status"] != "staging" or time.time() < state.get("next_rpc", 0):
        return state
    manifest, job = state["params"]["manifest"], state["params"]["job"]
    from .common import digest as json_digest

    fingerprint = json_digest(manifest)
    for name, source in state["files"].items():
        field = "data" if name == "data.sqlite" else "initialize"
        path = Path(source)
        if (
            path.is_symlink()
            or path.stat().st_size != manifest[field + "_bytes"]
            or digest(path) != manifest[field + "_sha256"]
        ):
            raise ValueError("Pending USD transfer source changed")
    phase = state["phase"]
    if phase == "uncertain":
        response = _call(
            root, state, socket, "training.stage.status", {"job": job}, transport
        )
        if response is None:
            return state
        if response["job"] != job:
            raise ValueError("USD staging job mismatch")
        if response["status"] == "missing":
            state["phase"] = "begin"
        elif response["manifest_sha256"] != fingerprint:
            raise ValueError("USD staging manifest changed")
        elif response["status"] == "staged":
            state.update(status="prepared", phase="staged")
        else:
            offsets = response["offsets"]
            for name in state["files"]:
                field = "data" if name == "data.sqlite" else "initialize"
                if (
                    type(offsets[name]) is not int
                    or not state["offsets"][name]
                    <= offsets[name]
                    <= manifest[field + "_bytes"]
                ):
                    raise ValueError("Invalid resumed USD staging offset")
            state.update(
                offsets={name: offsets[name] for name in state["files"]}, phase="chunks"
            )
    else:
        state["phase"] = "uncertain"
        write(root / "state.json", state)
        if phase == "begin":
            response = _call(
                root, state, socket, "training.stage.begin", state["params"], transport
            )
            if response is None:
                return state
            if response["job"] != job or response["manifest_sha256"] != fingerprint:
                raise ValueError("USD staging declaration mismatch")
            state["phase"] = "chunks"
        else:
            pending = next(
                (
                    name
                    for name in state["files"]
                    if state["offsets"][name]
                    < manifest[
                        ("data" if name == "data.sqlite" else "initialize") + "_bytes"
                    ]
                ),
                None,
            )
            if pending:
                offset = state["offsets"][pending]
                with Path(state["files"][pending]).open("rb") as stream:
                    stream.seek(offset)
                    chunk = stream.read(CHUNK)
                response = _call(
                    root,
                    state,
                    socket,
                    "training.stage.chunk",
                    {
                        "job": job,
                        "file": pending,
                        "offset": offset,
                        "data": base64.b64encode(chunk).decode("ascii"),
                        "sha256": hashlib.sha256(chunk).hexdigest(),
                    },
                    transport,
                )
                if response is None:
                    return state
                if response["next_offset"] != offset + len(chunk):
                    raise ValueError("USD staging acknowledgement mismatch")
                state["offsets"][pending] = response["next_offset"]
                state["phase"] = "chunks"
            else:
                response = _call(
                    root,
                    state,
                    socket,
                    "training.stage.finalize",
                    {"job": job, "manifest_sha256": fingerprint},
                    transport,
                )
                if response is None:
                    return state
                if (
                    response["job"] != job
                    or response["manifest"] != manifest
                    or response["status"] != "staged"
                ):
                    raise ValueError(
                        "Finalized USD stage differs from requested payload"
                    )
                state.update(status="prepared", phase="staged")
    write(root / "state.json", state)
    return state


def receive(
    root,
    socket,
    request,
    destination,
    transport=rpc,
    *,
    expected_job,
    expected_manifest,
):
    """Fetch only the quarantined result of this concrete approved request."""
    root, destination = Path(root), Path(destination)
    path = root / "incoming-result.json"
    temporary = destination.with_suffix(".incoming")
    state = (
        read(path)
        if path.exists()
        else {"request": request, "offset": 0, "next_rpc": 0}
    )
    if state["request"] != request:
        raise ValueError("Worker result request changed")
    if "sha256" in state and destination.exists():
        if destination.is_symlink() or digest(destination) != state["sha256"]:
            raise ValueError("Existing worker checkpoint differs")
        return True
    if time.time() < state["next_rpc"]:
        return False
    state["next_rpc"] = time.time() + 2.1
    write(path, state)
    op = "training.result.info" if "sha256" not in state else "training.result.chunk"
    params = {"request": request}
    if op.endswith("chunk"):
        params.update(
            offset=state["offset"],
            length=min(CHUNK, state["bytes"] - state["offset"]),
            sha256=state["sha256"],
        )
    try:
        response = transport(socket, op, params)
    except Denied as error:
        if str(error) == "Anfragelimit erreicht.":
            state["next_rpc"] = (int(time.time() // 60) + 1) * 60 + 0.1
            write(path, state)
            return False
        raise
    if op.endswith("info"):
        if response["job"] != expected_job or response["manifest"] != expected_manifest:
            raise ValueError("Returned job differs from the concrete USD approval")
        if (
            not isinstance(response["sha256"], str)
            or len(response["sha256"]) != 64
            or type(response["bytes"]) is not int
            or not 0 < response["bytes"] <= 2 * 1024**3
        ):
            raise ValueError("Invalid returned checkpoint declaration")
        state.update(
            sha256=response["sha256"], bytes=response["bytes"], job=response["job"]
        )
        if destination.exists():
            if destination.is_symlink() or digest(destination) != state["sha256"]:
                raise ValueError("Existing worker checkpoint differs")
            write(path, state)
            return True
        if temporary.exists() and (temporary.is_symlink() or temporary.stat().st_size):
            raise ValueError("Unexpected preexisting incoming result")
        if not temporary.exists():
            temporary.touch(mode=0o600, exist_ok=False)
    else:
        chunk = base64.b64decode(response["data"], validate=True)
        if (
            response["offset"] != state["offset"]
            or response["next_offset"] != state["offset"] + len(chunk)
            or not 0 < len(chunk) <= CHUNK
            or response["sha256"] != state["sha256"]
            or response["job"] != expected_job
            or state["offset"] + len(chunk) > state["bytes"]
        ):
            raise ValueError("Invalid returned checkpoint chunk")
        if not temporary.exists() and not state["offset"]:
            temporary.touch(mode=0o600, exist_ok=False)
        if temporary.is_symlink() or temporary.stat().st_size < state["offset"]:
            raise ValueError("Incoming checkpoint changed or truncated")
        # An interrupted local write may have reached disk before its atomic
        # cursor commit. Rewind only that known uncommitted tail.
        with temporary.open("r+b") as stream:
            stream.truncate(state["offset"])
            stream.seek(state["offset"])
            stream.write(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        state["offset"] += len(chunk)
        if state["offset"] == state["bytes"]:
            if digest(temporary) != state["sha256"]:
                raise ValueError("Returned checkpoint checksum mismatch")
            temporary.replace(destination)
            write(path, state)
            return True
    write(path, state)
    return False

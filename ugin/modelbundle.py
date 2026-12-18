"""Inference-only tensor bundles: strict JSON and stored NPY, never pickle."""

import json
import math
import zipfile

import numpy as np


def shapes(config, max_parameters):
    if isinstance(config, dict) and config.get("kind") == "graph":
        from .modelconfig import configuration, describe

        value = configuration(config)
        info = describe(value.spec)
        if info["parameters"] > max_parameters:
            raise ValueError("Graph exceeds receiver parameter budget")
        return info["shapes"]
    if not isinstance(config, dict) or set(config) != {
        "width",
        "layers",
        "heads",
        "context",
        "expansion",
        "checkpoint_blocks",
    }:
        raise ValueError("Invalid architecture fields")
    for key in ("width", "layers", "heads", "context", "expansion"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError("Architecture must contain positive integers")
    d, n, h, e = (config[k] for k in ("width", "layers", "heads", "expansion"))
    count = 259 * d + n * ((4 + 3 * e) * d * d + 2 * d) + d
    if (
        type(config["checkpoint_blocks"]) is not bool
        or d % h
        or (d // h) % 2
        or not 2 <= config["context"] <= 1048576
        or n > 4096
        or count > max_parameters
    ):
        raise ValueError("Architecture exceeds receiver limits")
    result = {"embedding.weight": (259, d), "norm.weight": (d,)}
    for i in range(n):
        for key, shape in {
            "norm1.weight": (d,),
            "norm2.weight": (d,),
            "qkv.weight": (3 * d, d),
            "attention_out.weight": (d, d),
            "gate.weight": (e * d, d),
            "up.weight": (e * d, d),
            "down.weight": (d, e * d),
        }.items():
            result[f"blocks.{i}.{key}"] = shape
    return result


def validate_history(history, complete):
    if (
        not isinstance(history, list)
        or len(history) > 32
        or type(complete) is not bool
        or any(
            not isinstance(h, str)
            or len(h) != 64
            or any(c not in "0123456789abcdef" for c in h)
            for h in history
        )
        or len(set(history)) != len(history)
    ):
        raise ValueError("Invalid training history")
    return list(history), complete


def export_bundle(model, path, source_sha256, max_parameters=1000000000):
    from dataclasses import asdict

    config = asdict(model.config)
    expected = shapes(config, max_parameters)
    lineage = getattr(model, "training_lineage", None)
    if lineage is None:
        history, complete = validate_history(
            getattr(model, "training_history", []),
            getattr(model, "history_complete", False),
        )
        metadata = {
            "schema": 2,
            "config": config,
            "source_sha256": source_sha256,
            "training_history": history,
            "history_complete": complete,
        }
    else:
        from .lineage import model_payload, summary

        lineage = model_payload(model)
        if type(model.history_complete) is not bool:
            raise ValueError("Invalid history completeness marker")
        metadata = {
            "schema": 3,
            "config": config,
            "source_sha256": source_sha256,
            "history_complete": model.history_complete,
            "lineage": summary(lineage),
        }
    state = model.state_dict()
    if set(expected) != set(state):
        raise ValueError("Unexpected model state")
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("metadata.json", json.dumps(metadata))
        if lineage is not None:
            archive.writestr("lineage.bin", lineage)
        for name, shape in expected.items():
            value = state[name].detach().cpu().float().numpy()
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError("Invalid tensor")
            with archive.open(name + ".npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, value, allow_pickle=False)


def _inspect_bundle(path, max_parameters=1000000000, load=False):
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if len(names) != len(set(names)) or "metadata.json" not in names:
            raise ValueError("Duplicate or missing bundle entries")
        meta_entry = archive.getinfo("metadata.json")
        if (
            meta_entry.file_size > 32768
            or meta_entry.compress_type != zipfile.ZIP_STORED
        ):
            raise ValueError("Invalid bundle metadata size/compression")
        metadata = json.loads(archive.read("metadata.json"))
        common = {"schema", "config", "source_sha256", "history_complete"}
        if (
            not isinstance(metadata, dict)
            or type(metadata.get("history_complete")) is not bool
        ):
            raise ValueError("Invalid bundle metadata")
        lineage = None
        extra = set()
        if metadata.get("schema") == 2 and set(metadata) == common | {
            "training_history"
        }:
            validate_history(metadata["training_history"], metadata["history_complete"])
        elif metadata.get("schema") == 3 and set(metadata) == common | {"lineage"}:
            from .lineage import MAX_BYTES, history, summary

            if "lineage.bin" not in names:
                raise ValueError("Missing exact training lineage")
            entry = archive.getinfo("lineage.bin")
            if (
                entry.file_size > MAX_BYTES
                or entry.compress_type != zipfile.ZIP_STORED
                or entry.flag_bits & 1
            ):
                raise ValueError("Invalid bounded lineage storage")
            lineage = archive.read(entry)
            if summary(lineage) != metadata["lineage"]:
                raise ValueError("Lineage counts or roots differ from metadata")
            metadata["training_history"] = history(lineage)
            extra.add("lineage.bin")
        else:
            raise ValueError("Invalid bundle schema/fields")
        expected = shapes(metadata["config"], max_parameters)
        if (
            set(names)
            != {"metadata.json", *(name + ".npy" for name in expected)} | extra
        ):
            raise ValueError("Unexpected bundle members")
        values = {}
        for name, shape in expected.items():
            entry = archive.getinfo(name + ".npy")
            if entry.compress_type != zipfile.ZIP_STORED or entry.flag_bits & 1:
                raise ValueError("Compressed/encrypted tensors are not accepted")
            expected_size = 4 * math.prod(shape)
            if not expected_size < entry.file_size <= expected_size + 1024:
                raise ValueError("Tensor size differs from declared architecture")
            with archive.open(entry) as stream:
                version = np.lib.format.read_magic(stream)
                if version != (1, 0):
                    raise ValueError("Only bounded NPY v1 tensors are accepted")
                actual_shape, fortran, dtype = np.lib.format.read_array_header_1_0(
                    stream, max_header_size=1024
                )
                if actual_shape != shape or fortran or dtype != np.dtype("float32"):
                    raise ValueError("Invalid tensor shape/order/dtype")
                if stream.tell() + expected_size != entry.file_size:
                    raise ValueError("Unexpected tensor payload size")
                if load:
                    value = (
                        np.frombuffer(stream.read(expected_size), dtype=np.float32)
                        .reshape(shape)
                        .copy()
                    )
                    if not np.isfinite(value).all():
                        raise ValueError("Nonfinite tensor")
                    values[name] = value
        return metadata, values, lineage


def inspect_bundle(path, max_parameters=1000000000, load=False):
    metadata, values, _ = _inspect_bundle(path, max_parameters, load)
    return metadata, values


def bundle_lineage(path, max_parameters=1000000000):
    """Read validated provenance without constructing a neural model."""
    from .lineage import legacy

    metadata, _, lineage = _inspect_bundle(path, max_parameters)
    return (
        lineage
        if lineage is not None
        else legacy(metadata["training_history"], metadata["history_complete"])
    )


def load_bundle(path, max_parameters=1000000000):
    import torch

    from .modeltypes import build_model, configuration

    metadata, arrays, lineage = _inspect_bundle(path, max_parameters, load=True)
    model = build_model(configuration(metadata["config"]))
    model.load_state_dict(
        {key: torch.from_numpy(value) for key, value in arrays.items()}
    )
    if lineage is not None:
        from .lineage import attach

        attach(model, lineage, metadata["history_complete"])
    else:
        model.training_history = metadata["training_history"]
        model.history_complete = metadata["history_complete"]
    return model.eval(), metadata

"""Bounded declarative neural DAGs. Specifications are data, never Python code."""

import copy
import json
import math
import re
import time
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .modelconfig import Limits, describe, integer  # noqa: F401
from .modelcore import BOS, EOS, PAD, VOCAB, RMSNorm, rotate


class CausalConv(nn.Module):
    def __init__(self, source, target, kernel, dilation):
        super().__init__()
        self.padding = (kernel - 1) * dilation
        self.conv = nn.Conv1d(source, target, kernel, dilation=dilation, bias=False)

    def forward(self, x):
        return self.conv(F.pad(x.transpose(1, 2), (self.padding, 0))).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = (
            self.qkv(x)
            .view(batch, length, 3, self.heads, width // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        result = F.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
        return self.out(result.transpose(1, 2).reshape(batch, length, width))


class GraphModel(nn.Module):
    def __init__(self, spec, limits=Limits()):
        super().__init__()
        info = describe(spec, limits)
        self.spec, self.limits, self.info = copy.deepcopy(spec), limits, info
        from .modeltypes import GraphConfig
        self.config = GraphConfig("graph", spec["context"], copy.deepcopy(spec))
        self.execution_deadline = None
        self.embedding = nn.Embedding(VOCAB, spec["embedding"])
        layers = []
        for node in spec["nodes"]:
            source = info["widths"][node["inputs"][0]]
            op = node["op"]
            if op == "linear":
                layer = nn.Linear(source, node["width"], bias=False)
            elif op == "causal_conv":
                layer = CausalConv(
                    source, node["width"], node["kernel"], node["dilation"]
                )
            elif op == "gru":
                layer = nn.GRU(source, node["width"], batch_first=True)
            elif op == "attention":
                layer = Attention(source, node["heads"])
            elif op == "rmsnorm":
                layer = RMSNorm(source)
            elif op == "silu":
                layer = nn.SiLU()
            elif op == "gelu":
                layer = nn.GELU()
            else:
                layer = nn.Identity()
            layers.append(layer)
        self.operations = nn.ModuleList(layers)
        self.head = nn.Linear(info["widths"][spec["output"]], VOCAB, bias=False)
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                if "bias" in name:
                    parameter.zero_()
                elif parameter.ndim > 1:
                    nn.init.normal_(parameter, std=0.02)

    def forward(self, tokens):
        if (
            self.execution_deadline is not None
            and time.monotonic() >= self.execution_deadline
        ):
            raise TimeoutError("Graph execution deadline reached")
        if (
            tokens.ndim != 2
            or not 1 <= tokens.shape[0] <= self.limits.max_batch
            or not 1 <= tokens.shape[1] <= self.spec["context"]
            or tokens.shape[0] * self.info["workspace_per_sample"]
            > self.limits.max_workspace
        ):
            raise ValueError("Batch/context exceeds graph resource budget")
        values = {"input": self.embedding(tokens)}
        for node, layer in zip(self.spec["nodes"], self.operations):
            if (
                self.execution_deadline is not None
                and time.monotonic() >= self.execution_deadline
            ):
                raise TimeoutError("Graph execution deadline reached")
            sources = [values[name] for name in node["inputs"]]
            if node["op"] == "concat":
                result = torch.cat(sources, dim=-1)
            elif node["op"] == "add":
                result = sources[0]
                for source in sources[1:]:
                    result = result + source
            elif node["op"] == "multiply":
                result = sources[0]
                for source in sources[1:]:
                    result = result * source
            elif node["op"] == "gru":
                result, _ = layer(sources[0])
            else:
                result = layer(sources[0])
            values[node["id"]] = result
        return self.head(values[self.spec["output"]])

    @torch.no_grad()
    def generate(self, tokens, max_new=128):
        integer(max_new, 0, 1_000_000)
        if not tokens or len(tokens) > self.spec["context"]:
            raise ValueError("Prompt outside graph context")
        self.eval()
        values = list(tokens)
        for _ in range(min(max_new, self.spec["context"] - len(values) + 1)):
            logits = self(torch.tensor([values], device=self.embedding.weight.device))[
                0, -1
            ]
            logits[BOS], logits[PAD] = -torch.inf, -torch.inf
            token = int(logits.argmax())
            values.append(token)
            if token == EOS:
                break
        return values[len(tokens) :]

    def grown(self, *args, **kwargs):
        raise ValueError("Graph changes require an explicit graph configuration and architecture review")


def save_graph(model, path, data_sha, steps):
    """Immutable float32 tensor bundle, without optimizer state or pickle."""
    if not re.fullmatch(r"[0-9a-f]{64}", data_sha):
        raise ValueError("Invalid training data hash")
    integer(steps, 0, 1_000_000)
    describe(model.spec, model.limits)
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr(
            "metadata.json",
            json.dumps(
                {
                    "schema": "ugin-graph-1",
                    "graph": model.spec,
                    "data_sha256": data_sha,
                    "steps": steps,
                    "initialization": "own_random",
                }
            ),
        )
        for name, tensor in model.state_dict().items():
            array = tensor.detach().cpu().float().numpy()
            if not np.isfinite(array).all():
                raise ValueError("Nonfinite graph tensor")
            with archive.open(name + ".npy", "w") as stream:
                np.lib.format.write_array(stream, array, allow_pickle=False)


def load_graph(path, limits=Limits()):
    """Validate shape and size before allocation; no archive extraction."""
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if len(names) != len(set(names)) or "metadata.json" not in names:
            raise ValueError("Duplicate or missing graph archive members")
        entry = archive.getinfo("metadata.json")
        if entry.file_size > 32768 or entry.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Invalid graph metadata storage")
        metadata = json.loads(archive.read(entry))
        if (
            not isinstance(metadata, dict)
            or set(metadata)
            != {"schema", "graph", "data_sha256", "steps", "initialization"}
            or metadata["schema"] != "ugin-graph-1"
            or metadata["initialization"] != "own_random"
            or not isinstance(metadata["data_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", metadata["data_sha256"])
        ):
            raise ValueError("Invalid graph metadata")
        integer(metadata["steps"], 0, 1_000_000)
        info = describe(metadata["graph"], limits)
        if set(names) != {"metadata.json", *(name + ".npy" for name in info["shapes"])}:
            raise ValueError("Unexpected graph tensors")
        arrays = {}
        for name, shape in info["shapes"].items():
            entry = archive.getinfo(name + ".npy")
            size = 4 * math.prod(shape)
            if (
                entry.compress_type != zipfile.ZIP_STORED
                or entry.flag_bits & 1
                or not size < entry.file_size <= size + 1024
            ):
                raise ValueError("Invalid graph tensor storage")
            with archive.open(entry) as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError("Unsupported tensor format")
                actual, fortran, dtype = np.lib.format.read_array_header_1_0(
                    stream, max_header_size=1024
                )
                if actual != shape or fortran or dtype != np.dtype("float32"):
                    raise ValueError("Invalid tensor shape/order/dtype")
                if stream.tell() + size != entry.file_size:
                    raise ValueError("Invalid graph tensor payload length")
                array = (
                    np.frombuffer(stream.read(size), dtype=np.float32)
                    .reshape(shape)
                    .copy()
                )
                if not np.isfinite(array).all():
                    raise ValueError("Nonfinite graph tensor")
                arrays[name] = torch.from_numpy(array)
    model = GraphModel(metadata["graph"], limits)
    model.load_state_dict(arrays, strict=True)
    return model.eval(), metadata

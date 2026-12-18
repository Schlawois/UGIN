"""Torch-free model configuration and tensor-shape validation.

Shared by training, queue submission and bundle inspection so that the
security services (system Python, no torch, small memory limit) apply the
same authoritative validation as the trainer. Importing this module never
loads torch; model construction stays in modelcore/graphmodel.
"""

import copy
import math
import re
from dataclasses import dataclass
from typing import Any

VOCAB, BOS, EOS, PAD = 259, 256, 257, 258


@dataclass(frozen=True)
class ModelConfig:
    width: int = 512
    layers: int = 8
    heads: int = 8
    context: int = 2048
    expansion: int = 3
    checkpoint_blocks: bool = True

    def validate(self):
        for name in ("width", "layers", "heads", "context", "expansion"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.width % self.heads or (self.width // self.heads) % 2:
            raise ValueError("Head width must be even and divide model width")
        if self.context < 2 or type(self.checkpoint_blocks) is not bool:
            raise ValueError("Invalid context/checkpoint configuration")

    def parameters(self):
        self.validate()
        d = self.width
        return VOCAB * d + self.layers * ((4 + 3 * self.expansion) * d * d + 2 * d) + d


# Training costs about three forward passes (forward, two backward products).
TRAIN_FLOPS_PER_FORWARD = 3


def flops_per_token(config, length=0):
    """Forward FLOPs of one token (a multiply-add counts 2): two per parameter
    plus causal attention over ``length`` positions in every layer. A
    deterministic, torch-free proxy for comparing procedures, not a timing;
    graph models count their parameters only."""
    flops = 2 * config.parameters()
    if isinstance(config, ModelConfig):
        flops += 2 * config.layers * length * config.width
    return flops


def train_flops(config, positions, rows):
    """Training FLOP proxy for ``positions`` input positions (padding
    included) spread over ``rows`` rows, at their mean row length."""
    return round(TRAIN_FLOPS_PER_FORWARD * positions
                 * flops_per_token(config, positions / rows if rows else 0))


@dataclass(frozen=True)
class Limits:
    """Receiver-owned limits; graph specifications cannot change these."""

    max_parameters: int = 2_000_000
    max_workspace: int = 8_000_000
    max_nodes: int = 32
    max_width: int = 256
    max_context: int = 1024
    max_batch: int = 8


def integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"Expected integer in [{low}, {high}]")
    return value


def describe(spec, limits=Limits()):
    """Infer every tensor shape and enforce budgets before allocating tensors.

    Workspace is a conservative operation-size estimate, not an OS memory limit.
    Graphs only reference earlier nodes and every declared node must reach output.
    """
    for value in vars(limits).values():
        integer(value, 1, 1_000_000_000)
    if (
        not isinstance(spec, dict)
        or set(spec) != {"schema", "context", "embedding", "nodes", "output"}
        or type(spec["schema"]) is not int
        or spec["schema"] != 1
    ):
        raise ValueError("Invalid graph schema")
    context = integer(spec["context"], 2, limits.max_context)
    width = integer(spec["embedding"], 2, limits.max_width)
    nodes = spec["nodes"]
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= limits.max_nodes:
        raise ValueError("Invalid node count")
    widths = {"input": width}
    shapes: dict[str, tuple[Any, ...]] = {"embedding.weight": (VOCAB, width)}
    workspace = context * width
    connections = {}
    for index, node in enumerate(nodes):
        if not isinstance(node, dict):
            raise ValueError("Graph nodes must be objects")
        name, op, inputs = (node.get(k) for k in ("id", "op", "inputs"))
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", name)
            or name in widths
            or not isinstance(inputs, list)
            or not 1 <= len(inputs) <= 4
            or any(not isinstance(x, str) or x not in widths for x in inputs)
        ):
            raise ValueError("Invalid node name, cycle or forward reference")
        allowed = {"id", "op", "inputs"}
        source = widths[inputs[0]]
        target = source
        prefix = f"operations.{index}."
        if op in ("linear", "causal_conv", "gru"):
            allowed.add("width")
            target = integer(node.get("width"), 2, limits.max_width)
        if op == "linear":
            shapes[prefix + "weight"] = (target, source)
        elif op == "causal_conv":
            allowed.update(("kernel", "dilation"))
            kernel = integer(node.get("kernel"), 1, 15)
            integer(node.get("dilation"), 1, 8)
            shapes[prefix + "conv.weight"] = (target, source, kernel)
            workspace += context * source * kernel
        elif op == "gru":
            shapes.update(
                {
                    prefix + "weight_ih_l0": (3 * target, source),
                    prefix + "weight_hh_l0": (3 * target, target),
                    prefix + "bias_ih_l0": (3 * target,),
                    prefix + "bias_hh_l0": (3 * target,),
                }
            )
            workspace += 8 * context * target
        elif op == "attention":
            allowed.add("heads")
            heads = integer(node.get("heads"), 1, 32)
            if source % heads or source // heads % 2:
                raise ValueError("Attention head width must be even")
            shapes[prefix + "qkv.weight"] = (3 * source, source)
            shapes[prefix + "out.weight"] = (source, source)
            workspace += 4 * context * source + heads * context * context
        elif op == "rmsnorm":
            shapes[prefix + "weight"] = (source,)
        elif op in ("silu", "gelu"):
            pass
        elif op in ("add", "multiply"):
            if len(inputs) < 2 or any(widths[x] != source for x in inputs):
                raise ValueError("Merge inputs must have equal widths")
        elif op == "concat":
            if len(inputs) < 2:
                raise ValueError("Concat requires multiple inputs")
            target = integer(sum(widths[x] for x in inputs), 2, limits.max_width)
        else:
            raise ValueError("Unknown graph operation")
        if set(node) != allowed or (
            op not in ("add", "multiply", "concat") and len(inputs) != 1
        ):
            raise ValueError("Unexpected graph fields or input arity")
        widths[name] = target
        connections[name] = inputs
        workspace += 4 * context * target
    output = spec["output"]
    if not isinstance(output, str) or output not in connections:
        raise ValueError("Output must reference a graph node")
    reached = {"input"}

    def visit(name):
        if name not in reached:
            reached.add(name)
            for source in connections[name]:
                visit(source)

    visit(output)
    if set(widths) != reached:
        raise ValueError("Unreachable graph node")
    shapes["head.weight"] = (VOCAB, widths[output])
    workspace += context * VOCAB
    parameters = sum(math.prod(shape) for shape in shapes.values())
    if parameters > limits.max_parameters or workspace > limits.max_workspace:
        raise ValueError("Graph exceeds parameter or operation-workspace budget")
    return {
        "widths": widths,
        "shapes": shapes,
        "parameters": parameters,
        "workspace_per_sample": workspace,
    }


@dataclass(frozen=True)
class GraphConfig:
    kind: str
    context: int
    spec: dict

    def validate(self):
        if (
            self.kind != "graph"
            or type(self.context) is not int
            or self.context != self.spec.get("context")
        ):
            raise ValueError("Graph context/configuration mismatch")
        describe(self.spec)

    def parameters(self):
        self.validate()
        return describe(self.spec)["parameters"]

    @property
    def width(self):
        return self.spec["embedding"]

    @property
    def layers(self):
        return len(self.spec["nodes"])


def configuration(value):
    if not isinstance(value, dict):
        raise ValueError("Model configuration must be an object")
    config: GraphConfig | ModelConfig
    if value.get("kind") == "graph":
        if set(value) != {"kind", "context", "spec"} or not isinstance(
            value["spec"], dict
        ):
            raise ValueError("Invalid graph model configuration fields")
        config = GraphConfig(**copy.deepcopy(value))
    else:
        config = ModelConfig(**value)
    config.validate()
    return config

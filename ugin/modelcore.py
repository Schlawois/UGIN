"""Scalable UGIN research model. Random weights, no tools or security authority."""

import ctypes
import sys
from dataclasses import asdict

import torch
from torch import nn
from torch.nn import functional as F

from .modelconfig import BOS, EOS, PAD, VOCAB, ModelConfig  # noqa: F401

# GPU worker processes sleep while they wait for the device instead of
# spinning a CPU core (owner: GPU before CPU). False keeps CUDA's default.
BLOCKING_SYNC = True
SCHEDULE_BLOCKING_SYNC = 0x4  # CU_CTX_SCHED_BLOCKING_SYNC = cudaDeviceScheduleBlockingSync


def _driver_schedule(index):
    driver = ctypes.CDLL("libcuda.so.1")  # process-global; no second runtime
    handle = ctypes.c_int()
    set_flags = (getattr(driver, "cuDevicePrimaryCtxSetFlags_v2", None)
                 or driver.cuDevicePrimaryCtxSetFlags)
    # 0 (CUDA_SUCCESS) or the first failing call's error code.
    return (driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(handle), index)
            or set_flags(handle, SCHEDULE_BLOCKING_SYNC))


def _runtime_schedule(index):
    runtime = ctypes.CDLL("libcudart.so.12")  # by soname: the copy torch loaded
    return runtime.cudaSetDevice(index) or runtime.cudaSetDeviceFlags(SCHEDULE_BLOCKING_SYNC)


def cuda_blocking_sync(device):
    """Before the process's first CUDA context: host threads that wait for
    ``device`` sleep instead of spinning. Kernels, streams, memory and results
    stay the same. A no-op on CPU, on Windows, once CUDA is initialised and
    without a CUDA library; an error keeps the default wait and is reported
    on stderr. Returns whether the flag was set."""
    device = torch.device(device)
    if (not BLOCKING_SYNC or device.type != "cuda" or sys.platform == "win32"
            or torch.cuda.is_initialized()):
        return False
    index = 0 if device.index is None else device.index
    for name, schedule in (("driver", _driver_schedule), ("runtime", _runtime_schedule)):
        try:
            code = schedule(index)
        except (OSError, AttributeError):  # library or symbol missing: try the next
            continue
        if code:
            print(f"[ugin cuda] blocking sync not set ({name} error {code}); "
                  "waiting for the GPU keeps spinning", file=sys.stderr, flush=True)
        return not code
    return False


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        value = x.float()
        return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)).to(
            x.dtype
        ) * self.weight


_ROPE: dict = {}


def rope(length, width, device):
    """RoPE (cos, sin) of positions 0..length-1, computed once per key."""
    key = (length, width, device)
    if key not in _ROPE:
        # Never inference tensors: a later training step may save them for backward.
        with torch.inference_mode(False), torch.no_grad():
            frequency = 1.0 / (
                10000 ** (torch.arange(0, width, 2, device=device).float() / width)
            )
            angles = torch.arange(length, device=device).float()[:, None] * frequency[None, :]
            _ROPE[key] = angles.cos(), angles.sin()
    return _ROPE[key]


def rotate(x, table=None):
    length, width = x.shape[-2:]
    cos, sin = rope(length, width, x.device) if table is None else table
    a, b = x[..., ::2].float(), x[..., 1::2].float()
    return (
        torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1)
        .flatten(-2)
        .to(x.dtype)
    )


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.width
        self.heads = config.heads
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.attention_out = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, config.expansion * d, bias=False)
        self.up = nn.Linear(d, config.expansion * d, bias=False)
        self.down = nn.Linear(config.expansion * d, d, bias=False)

    def forward(self, x):
        batch, length, width = x.shape
        qkv = (
            self.qkv(self.norm1(x))
            .view(batch, length, 3, self.heads, width // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        if torch.is_grad_enabled():  # training and its backward keep their path
            q, k, v = qkv.unbind(0)
            q, k = rotate(q), rotate(k)
        else:
            # q and k rotated in one call on their stacked view: the same
            # elementwise ops per value with half the kernel launches.
            (q, k), v = rotate(qkv[:2]).unbind(0), qkv[2]
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attention_out(
            attended.transpose(1, 2).reshape(batch, length, width)
        )
        normalized = self.norm2(x)
        return x + self.down(F.silu(self.gate(normalized)) * self.up(normalized))

    def decode(self, x, cache, table):
        """forward() for generate: ``x`` is the prompt (``cache`` None) or one
        token that continues the sequence whose rotated keys and values
        ``cache`` holds; ``table`` is the RoPE (cos, sin) of x's positions.
        Returns (x, new cache)."""
        batch, length, width = x.shape
        qkv = (
            self.qkv(self.norm1(x))
            .view(batch, length, 3, self.heads, width // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        (q, k), v = rotate(qkv[:2], table).unbind(0), qkv[2]  # one call, as in forward()
        if cache is not None:
            k, v = torch.cat((cache[0], k), dim=2), torch.cat((cache[1], v), dim=2)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        x = x + self.attention_out(
            attended.transpose(1, 2).reshape(batch, length, width)
        )
        normalized = self.norm2(x)
        return x + self.down(F.silu(self.gate(normalized)) * self.up(normalized)), (k, v)


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        config.validate()
        self.config = config
        self.embedding = nn.Embedding(VOCAB, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.width)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, tokens):
        if tokens.ndim != 2 or not 1 <= tokens.shape[1] <= self.config.context:
            raise ValueError("Sequence outside configured context")
        x = self.embedding(tokens)
        if self.training and self.config.checkpoint_blocks:
            # Imported only here: it pulls in sympy (~0.7 s at start-up), which
            # review, calibrate, export and infer processes never use.
            from torch.utils.checkpoint import checkpoint
        for block in self.blocks:
            x = (
                checkpoint(block, x, use_reentrant=False)
                if self.training and self.config.checkpoint_blocks
                else block(x)
            )
        return F.linear(self.norm(x), self.embedding.weight)

    @torch.inference_mode()
    def generate(self, tokens, max_new=128):
        if type(max_new) is not int or max_new < 0:
            raise ValueError("Invalid generation length")
        self.eval()
        values = list(tokens)
        if not values or len(values) > self.config.context:
            raise ValueError("Prompt outside context")
        device = self.embedding.weight.device
        cos, sin = rope(
            self.config.context, self.config.width // self.config.heads, device
        )
        caches = [None] * len(self.blocks)
        feed = torch.tensor([values], device=device)
        # No silent left truncation: a longer context requires an explicit config.
        for _ in range(min(max_new, self.config.context - len(values) + 1)):
            start = len(values) - feed.shape[1]
            table = cos[start : len(values)], sin[start : len(values)]
            x = self.embedding(feed)
            for index, block in enumerate(self.blocks):
                x, caches[index] = block.decode(x, caches[index], table)
            logits = F.linear(self.norm(x), self.embedding.weight)[0, -1].float()
            logits[BOS], logits[PAD] = -torch.inf, -torch.inf
            best = logits.argmax()
            token = int(best)
            values.append(token)
            if token == EOS:
                break
            # The next input is the argmax already on the device, not a new
            # upload of the same token.
            feed = best.view(1, 1)
        return values[len(tokens) :]

    def _heir(self, result):
        """``result`` continues this model's training history and lineage."""
        result.training_history = list(getattr(self, "training_history", []))
        result.history_complete = getattr(self, "history_complete", False)
        if hasattr(self, "training_lineage"):
            result.training_lineage = self.training_lineage
        result.train(self.training)
        return result

    def widened(self, width):
        """Wider model with the same logits (decision 17). The head width
        stays, so heads are added. Whatever a new unit writes into the stream
        starts at zero. The old stream is scaled by sqrt(width/old), so every
        norm sees the same mean square over more units (same epsilon: exact
        up to rounding); the norm weights undo the scale.

        Optimizer state must be restarted.
        """
        old, head = self.config.width, self.config.width // self.config.heads
        if type(width) is not int or width < old or width % head:
            raise ValueError("Width growth needs a multiple of the head width")
        values = asdict(self.config) | {"width": width, "heads": width // head}
        result = Model(ModelConfig(**values)).to(self.embedding.weight.device)
        scale = (width / old) ** 0.5
        source = self.state_dict()
        with torch.no_grad():
            for name, target in result.state_dict().items():
                value, kind = source[name], name.split(".")[-2]
                if kind.startswith("norm"):
                    # The final norm also undoes the scaled (tied) output embedding.
                    share = scale**-2 if kind == "norm" else 1 / scale
                    target.fill_(share)
                    target[:old] = value * share
                elif kind == "qkv":
                    for part in range(3):  # q, k and v keep their head positions
                        target[part * width : part * width + old, :old] = value[
                            part * old : (part + 1) * old
                        ]
                elif kind in ("gate", "up"):
                    target[: value.shape[0], :old] = value
                else:  # embedding, attention_out, down: what units write
                    target.zero_()
                    target[: value.shape[0], : value.shape[1]] = value * scale
        return self._heir(result)

    def grown(self, layers=0, context=None):
        """Deeper model with the same logits: identity residuals in new blocks.

        Optimizer state must be restarted.
        """
        if type(layers) is not int or layers < 0:
            raise ValueError("Growth requires nonnegative layer count")
        target = self.config.context if context is None else context
        if type(target) is not int or target < self.config.context:
            raise ValueError("Context growth cannot shrink")
        values = asdict(self.config) | {
            "layers": self.config.layers + layers,
            "context": target,
        }
        result = Model(ModelConfig(**values)).to(self.embedding.weight.device)
        result.load_state_dict(self.state_dict(), strict=False)
        for block in result.blocks[self.config.layers :]:
            nn.init.zeros_(block.attention_out.weight)
            nn.init.zeros_(block.down.weight)
        return self._heir(result)

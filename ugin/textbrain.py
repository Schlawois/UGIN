"""UGIN-eigener kausaler Byte-Transformer mit manueller Rückwärtsrechnung.

Keine Fremdgewichte und kein importiertes ML-Framework. Gemeinsame Repräsentation
für Text, Fachbereiche und Code. Modelltext besitzt keinerlei Werkzeugautorität.
Die bekannten Verfahren Transformer und Adam werden in docs/V0_2.md attribuiert.
"""

import hashlib
import io
import json
import math
import zipfile
from dataclasses import asdict, dataclass
from typing import TypedDict

import numpy as np

from .capacity import DEFAULT_MEMORY, estimated_bytes, microbatch_size
from .common import Denied, canonical

VOCAB, BOS, EOS, PAD = 259, 256, 257, 258


class DomainMetrics(TypedDict):
    nll: float
    byte_accuracy: float
    tokens: int
    examples: int
    anchor_nll: float | None


@dataclass(frozen=True)
class Architecture:
    width: int = 32
    heads: int = 4
    layers: int = 1
    context: int = 128

    def validate(self):
        values = (self.width, self.heads, self.layers, self.context)
        if any(type(v) is not int for v in values):
            raise Denied("Architekturparameter müssen ganze Zahlen sein.")
        if not (
            8 <= self.width <= 128
            and 1 <= self.heads <= 8
            and self.width % self.heads == 0
            and 1 <= self.layers <= 6
            and 16 <= self.context <= 1024
        ):
            raise Denied("Architektur überschreitet das CPU-/Speicherbudget.")
        if estimated_bytes(self, 1, self.context) > DEFAULT_MEMORY:
            raise Denied("Architektur überschreitet das geschätzte Speicherbudget.")


def encode(text):
    return list(text.encode("utf-8"))


def decode(tokens):
    text = bytes(int(t) for t in tokens if 0 <= t < 256).decode(
        "utf-8", errors="replace"
    )
    return "".join(c for c in text if c in "\n\t" or ord(c) >= 32).replace("\x7f", "")


def prefix(question, domain="Sprache"):
    return f"Fach: {domain}\nDu: {question.strip()}\nUGIN: "


def softmax(x):
    shifted = x - x.max(axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / ex.sum(axis=-1, keepdims=True)


def norm_forward(x, gain, bias):
    centered = x - x.mean(axis=-1, keepdims=True)
    inv = 1 / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-5)
    normalized = centered * inv
    return normalized * gain + bias, (normalized, inv, gain)


def norm_backward(dy, cache):
    normalized, inv, gain = cache
    scaled = dy * gain
    dx = inv * (
        scaled
        - scaled.mean(axis=-1, keepdims=True)
        - normalized * (scaled * normalized).mean(axis=-1, keepdims=True)
    )
    axes = tuple(range(dy.ndim - 1))
    return dx, (dy * normalized).sum(axis=axes), dy.sum(axis=axes)


class TextBrain:
    format_version = 2

    def __init__(self, architecture=None, seed=271):
        self.arch = architecture or Architecture()
        self.arch.validate()
        d = self.arch.width
        rng = np.random.default_rng(seed)
        self.weights = {}
        self.adapters = {}
        self.domain_routes = {}
        self.disabled_domains = set()
        self.steps, self.optimizer_t = 0, 0
        self.optimizer_steps = {}
        self.m, self.v = {}, {}
        self.corpus = None

        def random(shape, scale=0.02):
            return rng.normal(0, scale, shape).astype(np.float32)

        self.weights["tokens"] = random((VOCAB, d))
        self.weights["positions"] = random((self.arch.context, d))
        for layer in range(self.arch.layers):
            self.weights.update(self.new_block(layer, rng))
        self.weights["final_gain"] = np.ones(d, dtype=np.float32)
        self.weights["final_bias"] = np.zeros(d, dtype=np.float32)
        self.weights["output"] = random((d, VOCAB), 1 / math.sqrt(d))
        self.weights["output_bias"] = np.zeros(VOCAB, dtype=np.float32)

    def new_block(self, layer, rng, identity=False):
        d = self.arch.width
        w = {}
        for sub in ("attn", "ff"):
            w[f"l{layer}_{sub}_gain"] = np.ones(d, dtype=np.float32)
            w[f"l{layer}_{sub}_bias"] = np.zeros(d, dtype=np.float32)
        for key, shape in [
            ("qkv", (d, 3 * d)),
            ("projection", (d, d)),
            ("ff1", (d, 4 * d)),
            ("ff2", (4 * d, d)),
        ]:
            value = rng.normal(0, 0.08 / math.sqrt(max(1, d / 32)), shape).astype(
                np.float32
            )
            if identity and key in ("projection", "ff2"):
                value[:] = 0
            w[f"l{layer}_{key}"] = value
        w[f"l{layer}_ff1_bias"] = np.zeros(4 * d, dtype=np.float32)
        w[f"l{layer}_ff2_bias"] = np.zeros(d, dtype=np.float32)
        return w

    def clone(self):
        result = TextBrain(self.arch)
        result.weights = {k: v.copy() for k, v in self.weights.items()}
        result.m = {k: v.copy() for k, v in self.m.items()}
        result.v = {k: v.copy() for k, v in self.v.items()}
        result.adapters = dict(self.adapters)
        result.domain_routes = dict(self.domain_routes)
        result.disabled_domains = set(self.disabled_domains)
        result.steps, result.optimizer_t, result.corpus = (
            self.steps,
            self.optimizer_t,
            self.corpus,
        )
        result.optimizer_steps = dict(self.optimizer_steps)
        return result

    def resolve_domain(self, domain):
        seen: set[str] = set()
        while domain in self.domain_routes:
            if domain in seen or len(seen) >= 48:
                raise Denied("Zyklische Fachzuordnung.")
            seen.add(domain)
            domain = self.domain_routes[domain]
        return domain

    def add_adapter(self, domain, rank=4):
        if (
            not isinstance(domain, str)
            or not 1 <= len(domain) <= 80
            or type(rank) is not int
            or not 1 <= rank <= 16
        ):
            raise Denied("Ungültiger Fachadapter.")
        if domain in self.adapters:
            return
        if len(self.adapters) >= 24:
            raise Denied("Fachadapterbudget ausgeschöpft.")
        key = "adapter_" + hashlib.sha256(domain.encode()).hexdigest()[:16]
        rng = np.random.default_rng(int(key[-8:], 16))
        self.adapters[domain] = {"key": key, "rank": rank}
        self.weights[key + "_a"] = rng.normal(0, 0.02, (self.arch.width, rank)).astype(
            np.float32
        )
        self.weights[key + "_b"] = np.zeros((rank, self.arch.width), dtype=np.float32)

    def grow(self, layers=1, context=None):
        if type(layers) is not int or not 0 <= layers <= 2:
            raise Denied("Pro Experiment höchstens zwei zusätzliche Schichten.")
        new_arch = Architecture(
            self.arch.width,
            self.arch.heads,
            self.arch.layers + layers,
            context or self.arch.context,
        )
        new_arch.validate()
        if new_arch.context < self.arch.context:
            raise Denied("Kontext darf nicht stillschweigend schrumpfen.")
        result = self.clone()
        rng = np.random.default_rng(710 + self.steps)
        for layer in range(self.arch.layers, new_arch.layers):
            result.weights.update(result.new_block(layer, rng, identity=True))
        if new_arch.context > self.arch.context:
            added = rng.normal(
                0, 0.02, (new_arch.context - self.arch.context, self.arch.width)
            ).astype(np.float32)
            result.weights["positions"] = np.concatenate(
                [result.weights["positions"], added]
            )
            # Momentumform ändert sich; alte Zeilen bleiben erhalten.
            for table in (result.m, result.v):
                if "positions" in table:
                    table["positions"] = np.concatenate(
                        [table["positions"], np.zeros_like(added)]
                    )
        result.arch = new_arch
        return result

    def prune(self):
        if self.arch.layers <= 1:
            raise Denied(
                "Mindestens eine gemeinsame Transformer-Schicht bleibt erhalten."
            )
        result = self.clone()
        prefix = f"l{self.arch.layers - 1}_"
        for table in (result.weights, result.m, result.v, result.optimizer_steps):
            for key in list(table):
                if key.startswith(prefix):
                    del table[key]
        result.arch = Architecture(
            self.arch.width, self.arch.heads, self.arch.layers - 1, self.arch.context
        )
        return result

    def forward(self, tokens, domains=None, training=False):
        tokens = np.asarray(tokens, dtype=np.int64)
        if (
            tokens.ndim != 2
            or tokens.shape[1] > self.arch.context
            or tokens.size == 0
            or (tokens < 0).any()
            or (tokens >= VOCAB).any()
        ):
            raise Denied("Ungültige Tokenform oder Kontextlänge.")
        batch, length = tokens.shape
        d, heads = self.arch.width, self.arch.heads
        head_width = d // heads
        w = self.weights
        x = w["tokens"][tokens] + w["positions"][None, :length]
        caches = []
        mask = np.triu(np.ones((length, length), dtype=bool), 1)
        for layer in range(self.arch.layers):
            k = f"l{layer}_"
            normalized, nc1 = norm_forward(x, w[k + "attn_gain"], w[k + "attn_bias"])
            qkv = (
                (normalized @ w[k + "qkv"])
                .reshape(batch, length, 3, heads, head_width)
                .transpose(2, 0, 3, 1, 4)
            )
            q, keys, values = qkv
            scores = (q @ keys.swapaxes(-1, -2)) / math.sqrt(head_width)
            scores[:, :, mask] = -1e9
            attention = softmax(scores)
            mixed = (attention @ values).transpose(0, 2, 1, 3).reshape(batch, length, d)
            residual = x + mixed @ w[k + "projection"]
            normalized2, nc2 = norm_forward(
                residual, w[k + "ff_gain"], w[k + "ff_bias"]
            )
            activation = np.tanh(normalized2 @ w[k + "ff1"] + w[k + "ff1_bias"])
            x = residual + activation @ w[k + "ff2"] + w[k + "ff2_bias"]
            if training:
                caches.append(
                    (
                        normalized,
                        nc1,
                        q,
                        keys,
                        values,
                        attention,
                        mixed,
                        normalized2,
                        nc2,
                        activation,
                    )
                )
        adapter_caches = []
        if domains is not None:
            if len(domains) != batch:
                raise Denied("Fachkennung passt nicht zur Batchgröße.")
            base = x
            resolved = [
                self.resolve_domain(domain)
                if domain not in self.disabled_domains
                else ""
                for domain in domains
            ]
            for domain, settings in self.adapters.items():
                if domain in self.disabled_domains:
                    continue
                selector = (np.array(resolved) == domain).astype(np.float32)[
                    :, None, None
                ]
                if not selector.any():
                    continue
                key = settings["key"]
                activation = np.tanh(base @ w[key + "_a"])
                x = x + selector * (activation @ w[key + "_b"])
                adapter_caches.append((key, selector, activation, base))
        normalized, final_cache = norm_forward(x, w["final_gain"], w["final_bias"])
        logits = normalized @ w["output"] + w["output_bias"]
        if training:
            return logits, (tokens, caches, adapter_caches, normalized, final_cache)
        return logits

    def representation(self, text, domain="Sprache"):
        tokens = [BOS] + encode(text)
        if len(tokens) > self.arch.context:
            tokens = tokens[-self.arch.context :]
        _, cache = self.forward(np.asarray([tokens]), [domain], training=True)
        vector = cache[3][0, -1].copy()
        norm = float(np.linalg.norm(vector))
        return vector / max(norm, 1e-8)

    def loss_grad(self, x, y, mask, domains=None, gradients=True):
        if gradients:
            logits, cache = self.forward(x, domains, training=True)
        else:
            logits = self.forward(x, domains)
        p = softmax(logits)
        bi, ti = np.indices(y.shape)
        total = max(float(mask.sum()), 1)
        loss = float((-np.log(np.maximum(p[bi, ti, y], 1e-12)) * mask).sum() / total)
        accuracy = float(((p.argmax(axis=-1) == y) * mask).sum() / total)
        if not gradients:
            return loss, accuracy
        tokens, caches, adapters, normalized, final_cache = cache
        grads = {}
        delta = p.copy()
        delta[bi, ti, y] -= 1
        delta *= mask[..., None] / total

        def outer(a, b):
            return a.reshape(-1, a.shape[-1]).T @ b.reshape(-1, b.shape[-1])

        w = self.weights
        grads["output"], grads["output_bias"] = (
            outer(normalized, delta),
            delta.sum(axis=(0, 1)),
        )
        dx, grads["final_gain"], grads["final_bias"] = norm_backward(
            delta @ w["output"].T, final_cache
        )
        adapter_dx = dx.copy()
        for key, selector, activation, base in adapters:
            da = dx * selector
            grads[key + "_b"] = outer(activation, da)
            inner = (da @ w[key + "_b"].T) * (1 - activation**2)
            grads[key + "_a"] = outer(base, inner)
            adapter_dx += inner @ w[key + "_a"].T
        dx = adapter_dx
        batch, length = tokens.shape
        d, heads = self.arch.width, self.arch.heads
        head_width = d // heads
        for layer in reversed(range(self.arch.layers)):
            k = f"l{layer}_"
            n1, nc1, q, keys, values, attention, mixed, n2, nc2, activation = caches[
                layer
            ]
            grads[k + "ff2"], grads[k + "ff2_bias"] = (
                outer(activation, dx),
                dx.sum(axis=(0, 1)),
            )
            hidden_grad = (dx @ w[k + "ff2"].T) * (1 - activation**2)
            grads[k + "ff1"], grads[k + "ff1_bias"] = (
                outer(n2, hidden_grad),
                hidden_grad.sum(axis=(0, 1)),
            )
            residual_grad, grads[k + "ff_gain"], grads[k + "ff_bias"] = norm_backward(
                hidden_grad @ w[k + "ff1"].T, nc2
            )
            residual_grad += dx
            grads[k + "projection"] = outer(mixed, residual_grad)
            dmixed = (
                (residual_grad @ w[k + "projection"].T)
                .reshape(batch, length, heads, head_width)
                .transpose(0, 2, 1, 3)
            )
            dattention = dmixed @ values.swapaxes(-1, -2)
            dvalues = attention.swapaxes(-1, -2) @ dmixed
            dscores = (
                attention
                * (dattention - (dattention * attention).sum(axis=-1, keepdims=True))
                / math.sqrt(head_width)
            )
            dq = dscores @ keys
            dk = dscores.swapaxes(-1, -2) @ q
            dqkv = (
                np.stack([dq, dk, dvalues], axis=0)
                .transpose(1, 3, 0, 2, 4)
                .reshape(batch, length, 3 * d)
            )
            grads[k + "qkv"] = outer(n1, dqkv)
            attention_grad, grads[k + "attn_gain"], grads[k + "attn_bias"] = (
                norm_backward(dqkv @ w[k + "qkv"].T, nc1)
            )
            dx = residual_grad + attention_grad
        grads["positions"] = np.zeros_like(w["positions"])
        grads["positions"][:length] = dx.sum(axis=0)
        grads["tokens"] = np.zeros_like(w["tokens"])
        np.add.at(grads["tokens"], tokens.ravel(), dx.reshape(-1, d))
        for key in w:
            if key not in grads:
                grads[key] = np.zeros_like(w[key])
        return loss, accuracy, grads

    def update(self, grads, learning_rate=0.001, trainable=None):
        if not all(np.isfinite(g).all() for g in grads.values()):
            raise Denied("Nicht endlicher Gradient; Kandidat verworfen.")
        keys = set(self.weights) if trainable is None else set(trainable)
        if not keys or not keys <= set(self.weights):
            raise Denied("Ungültige Menge trainierbarer Parameter.")
        norm = math.sqrt(
            sum(float((grads[k].astype(np.float64) ** 2).sum()) for k in keys)
        )
        scale = min(1.0, 1.0 / max(norm, 1e-8))
        self.optimizer_t += 1
        for key, param in self.weights.items():
            if key not in keys:
                continue
            grad = grads[key] * scale
            default_t = self.optimizer_t - 1 if key in self.m else 0
            self.optimizer_steps[key] = self.optimizer_steps.get(key, default_t) + 1
            parameter_t = self.optimizer_steps[key]
            self.m.setdefault(key, np.zeros_like(param))
            self.v.setdefault(key, np.zeros_like(param))
            self.m[key] = 0.9 * self.m[key] + 0.1 * grad
            self.v[key] = 0.999 * self.v[key] + 0.001 * grad**2
            param -= (
                learning_rate
                * (self.m[key] / (1 - 0.9**parameter_t))
                / (np.sqrt(self.v[key] / (1 - 0.999**parameter_t)) + 1e-8)
            )
            if not np.isfinite(param).all():
                raise Denied("Nicht endliche Gewichte; Kandidat verworfen.")
        self.steps += 1

    def generate(
        self,
        prompt,
        domain="Sprache",
        max_tokens=160,
        temperature=0.0,
        seed=1,
        should_stop=lambda: False,
    ):
        if (
            not isinstance(prompt, str)
            or len(prompt.encode()) > 20000
            or not 1 <= max_tokens <= 512
        ):
            raise Denied("Generierung überschreitet Eingabe-/Ausgabebudget.")
        if not 0 <= temperature <= 2:
            raise Denied("Ungültige Samplingtemperatur.")
        tokens = [BOS] + encode(prompt)
        produced = []
        rng = np.random.default_rng(seed)
        for _ in range(max_tokens):
            if should_stop():
                break
            window = np.array([tokens[-self.arch.context :]], dtype=np.int64)
            logits = self.forward(window, [domain])[0, -1].copy()
            logits[[BOS, PAD]] = -1e9
            if temperature == 0:
                chosen = int(logits.argmax())
            else:
                chosen = int(rng.choice(VOCAB, p=softmax(logits / temperature)))
            if chosen == EOS:
                break
            produced.append(chosen)
            tokens.append(chosen)
        return decode(produced)

    def train(
        self,
        epochs=80,
        seed=1,
        should_stop=lambda: False,
        progress=lambda *_: None,
        domains=None,
        trainable=None,
        focus_domain=None,
        focus_family=None,
        memory_limit=DEFAULT_MEMORY,
    ):
        from .corpus import builtin_corpus, make_batch, training_sample

        corpus = self.corpus or builtin_corpus()
        examples = corpus.select("train", domains)
        if not examples:
            raise Denied("Keine geprüften Trainingsbeispiele für dieses Ziel.")
        rng = np.random.default_rng(seed + self.steps)
        last_loss = None
        chunk = 0
        for step in range(epochs):
            if should_stop():
                return {
                    "interrupted": True,
                    "loss": last_loss,
                    "updates": step,
                    "epochs": step,
                }
            sample = training_sample(corpus, rng, domains, focus_domain, focus_family)
            x, y, mask, domains_batch = make_batch(sample, self.arch.context, rng=rng)
            chunk = microbatch_size(self.arch, x.shape[1], len(sample), memory_limit)
            total = max(float(mask.sum()), 1.0)
            last_loss = 0.0
            grads = {}
            for start in range(0, len(sample), chunk):
                if should_stop():
                    return {
                        "interrupted": True,
                        "loss": last_loss,
                        "updates": step,
                        "epochs": step,
                    }
                end = min(start + chunk, len(sample))
                part_loss, _, part = self.loss_grad(
                    x[start:end],
                    y[start:end],
                    mask[start:end],
                    domains_batch[start:end],
                )
                factor = float(mask[start:end].sum()) / total
                last_loss += part_loss * factor
                for key, value in part.items():
                    if key not in grads:
                        grads[key] = value * factor
                    else:
                        grads[key] += value * factor
            if should_stop():
                return {"interrupted": True, "loss": last_loss, "updates": step, "epochs": step}
            self.update(grads, trainable=trainable)
            if step % 10 == 0:
                progress(step, last_loss)
        return {
            "interrupted": False,
            "loss": last_loss,
            "updates": epochs,
            "epochs": epochs,
            "train_digest": corpus.split_digest("train"),
            "optimizer_t": self.optimizer_t,
            "focus_domain": focus_domain,
            "focus_family": focus_family,
            "microbatch": chunk,
            "memory_limit": memory_limit,
        }

    def evaluate(self, split="validation"):
        from .corpus import builtin_corpus, make_batch

        corpus = self.corpus or builtin_corpus()
        rows = corpus.select(split)
        results: dict[str, DomainMetrics] = {}
        for domain in sorted({r.domain for r in rows}):
            selected = [r for r in rows if r.domain == domain]
            # Deterministischer, begrenzter Kontrollsatz. Größere Datenimporte
            # verändern die Prüfmenge nicht stillschweigend.
            base = builtin_corpus().select(split, [domain])
            anchors = sorted(base, key=lambda r: r.id)[:8]
            base_ids = {r.id for r in base}
            novel = sorted(
                [r for r in selected if r.id not in base_ids], key=lambda r: r.id
            )[:4]
            selected = anchors + (
                novel if novel else sorted(base, key=lambda r: r.id)[8:12]
            )
            if not selected:
                selected = sorted(
                    [r for r in rows if r.domain == domain], key=lambda r: r.id
                )[:12]
            total_loss, total_acc, total_tokens = 0.0, 0.0, 0.0
            anchor_loss, anchor_tokens = 0.0, 0.0
            for start in range(0, len(selected), 4):
                x, y, mask, domains_batch = make_batch(
                    selected[start : start + 4], self.arch.context
                )
                loss, accuracy = self.loss_grad(
                    x, y, mask, domains_batch, gradients=False
                )
                count = float(mask.sum())
                total_loss += loss * count
                total_acc += accuracy * count
                total_tokens += count
                if start < len(anchors):
                    anchor_loss += loss * count
                    anchor_tokens += count
            if total_tokens:
                results[domain] = {
                    "nll": total_loss / total_tokens,
                    "byte_accuracy": total_acc / total_tokens,
                    "tokens": int(total_tokens),
                    "examples": len(selected),
                    "anchor_nll": anchor_loss / anchor_tokens
                    if anchor_tokens
                    else None,
                }
        if not results:
            raise Denied("Keine unabhängigen Prüfbeispiele vorhanden.")
        count = sum(v["tokens"] for v in results.values())
        nll = sum(v["nll"] * v["tokens"] for v in results.values()) / count
        accuracy = (
            sum(v["byte_accuracy"] * v["tokens"] for v in results.values()) / count
        )
        return {
            "split": split,
            "nll": nll,
            "perplexity": math.exp(min(nll, 30)),
            "accuracy": accuracy,
            "metric": "Antwort-Bytevorhersage, keine Aufgabenlösungs-/Intelligenzquote",
            "count": count,
            "domains": {k: v["byte_accuracy"] for k, v in results.items()},
            "domain_details": results,
            "corpus_digest": corpus.split_digest(split),
            "steps": self.steps,
            "architecture": asdict(self.arch),
            "parameters": sum(v.size for v in self.weights.values()),
        }

    def encode(self):
        metadata = {
            "schema": self.format_version,
            "architecture": asdict(self.arch),
            "adapters": self.adapters,
            "steps": self.steps,
            "optimizer_t": self.optimizer_t,
            "domain_routes": self.domain_routes,
            "disabled_domains": sorted(self.disabled_domains),
            "optimizer_steps": self.optimizer_steps,
        }
        arrays = {f"w_{k}": v for k, v in self.weights.items()}
        arrays.update({f"m_{k}": v for k, v in self.m.items()})
        arrays.update({f"v_{k}": v for k, v in self.v.items()})
        arrays["metadata"] = np.frombuffer(canonical(metadata), dtype=np.uint8)
        output = io.BytesIO()
        np.savez_compressed(output, **arrays)
        return output.getvalue()

    @classmethod
    def decode(cls, payload):
        if len(payload) > 32 * 1024**2:
            raise Denied("Textmodell überschreitet Dateibudget.")
        try:
            with zipfile.ZipFile(io.BytesIO(payload)) as container:
                infos = container.infolist()
                if (
                    len(infos) > 400
                    or sum(i.file_size for i in infos) > 40 * 1024**2
                    or any(i.file_size > 4 * 1024**2 for i in infos)
                ):
                    raise ValueError("Entpacktes Modell zu groß")
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                raw_meta = archive["metadata"]
                if (
                    raw_meta.dtype != np.uint8
                    or raw_meta.ndim != 1
                    or raw_meta.size > 20000
                ):
                    raise ValueError("Ungültige Metadaten")
                metadata = json.loads(raw_meta.tobytes())
                required = {
                    "schema",
                    "architecture",
                    "adapters",
                    "steps",
                    "optimizer_t",
                }
                if (
                    not required <= set(metadata)
                    or set(metadata)
                    - required
                    - {"domain_routes", "disabled_domains", "optimizer_steps"}
                    or metadata["schema"] != 2
                ):
                    raise ValueError("Falsches Modellschema")
                model = cls(Architecture(**metadata["architecture"]))
                if (
                    not isinstance(metadata["adapters"], dict)
                    or len(metadata["adapters"]) > 24
                ):
                    raise ValueError("Ungültiges Adaptermanifest")
                for domain, settings in metadata["adapters"].items():
                    model.add_adapter(domain, settings["rank"])
                if model.adapters != metadata["adapters"]:
                    raise ValueError("Adapterkennung stimmt nicht")
                routes = metadata.get("domain_routes", {})
                disabled = metadata.get("disabled_domains", [])
                if (
                    not isinstance(routes, dict)
                    or len(routes) > 48
                    or not isinstance(disabled, list)
                    or len(disabled) > 24
                ):
                    raise ValueError("Ungültige Fachzustände")
                for source, target in routes.items():
                    if (
                        not isinstance(source, str)
                        or not 1 <= len(source) <= 80
                        or target not in model.adapters
                    ):
                        raise ValueError("Ungültige Fachroute")
                if any(
                    not isinstance(d, str) or d not in model.adapters for d in disabled
                ):
                    raise ValueError("Unbekannte deaktivierte Fachadapter")
                model.domain_routes, model.disabled_domains = routes, set(disabled)
                for domain in routes:
                    model.resolve_domain(domain)
                expected = {"metadata"} | {f"w_{k}" for k in model.weights}
                for table_name in ("m", "v"):
                    keys = [
                        key for key in archive.files if key.startswith(table_name + "_")
                    ]
                    table = getattr(model, table_name)
                    for key in keys:
                        param = key[2:]
                        if param not in model.weights:
                            raise ValueError("Unbekannter Optimizerparameter")
                        table[param] = archive[key].copy()
                        expected.add(key)
                if set(archive.files) != expected:
                    raise ValueError("Unbekannte Checkpointfelder")
                for key, expected_array in list(model.weights.items()):
                    value = archive["w_" + key]
                    if (
                        value.dtype != np.float32
                        or value.shape != expected_array.shape
                        or not np.isfinite(value).all()
                    ):
                        raise ValueError("Ungültige Gewichte")
                    model.weights[key] = value.copy()
                    for table in (model.m, model.v):
                        if key in table and (
                            table[key].dtype != np.float32
                            or table[key].shape != value.shape
                            or not np.isfinite(table[key]).all()
                        ):
                            raise ValueError("Ungültiger Optimizerzustand")
                for field in ("steps", "optimizer_t"):
                    if (
                        type(metadata[field]) is not int
                        or not 0 <= metadata[field] <= 10**12
                    ):
                        raise ValueError("Ungültiger Trainingszähler")
                model.steps, model.optimizer_t = (
                    metadata["steps"],
                    metadata["optimizer_t"],
                )
                optimizer_steps = metadata.get("optimizer_steps", {})
                if not isinstance(optimizer_steps, dict) or any(
                    k not in model.weights
                    or type(t) is not int
                    or not 0 <= t <= model.optimizer_t
                    for k, t in optimizer_steps.items()
                ):
                    raise ValueError("Ungültige parameterbezogene Optimizerzähler")
                model.optimizer_steps = optimizer_steps
                for parameter in model.m:
                    model.optimizer_steps.setdefault(parameter, model.optimizer_t)
                return model
        except Exception as exc:
            raise Denied("Textcheckpoint beschädigt oder ungültig.") from exc

    def predict(self, domain, a, b):
        # Kompatibler expliziter Diagnosebefehl, kein Aufruf des alten MLP.
        import re

        from .corpus import START_DOMAINS

        name = START_DOMAINS[domain]
        question = f"{a}+{b}=?" if domain < 3 else f"Vergleiche {a} und {b}."
        answer = self.generate(prefix(question, name), name, max_tokens=32)
        match = re.search(r"-?\d+", answer)
        return {
            "answer": match.group() if match else answer or "(keine Ausgabe)",
            "warning": "Ungeprüfte Ausgabe des eigenen Byte-Transformers; kein exaktes Werkzeug.",
        }

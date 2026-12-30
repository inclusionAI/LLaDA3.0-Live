"""Thinker layers in MLX. Mirrors llada_live_thinker/modeling_llada_live.py.

Everything works on a single unpadded row: hidden states are [tokens, width].
Norms, routing and the KDA recurrence stay in FP32, like the PyTorch path.
"""

import math

import mlx.core as mx
import mlx.nn as nn


def limit_buffer_cache(size=2 << 30):
    """Cap the freed buffers MLX keeps, unless the caller already chose a lower limit.

    By default there is no practical cap. The attention scores of each step are a
    little larger than the last ones, so their buffers are never reused and a long
    call would fill the memory of the Mac.
    """
    previous = mx.set_cache_limit(size)
    if previous < size:
        mx.set_cache_limit(previous)


def rms_norm(x, weight, eps, gate=None):
    y = x.astype(mx.float32)
    y = y * mx.rsqrt(mx.mean(mx.square(y), axis=-1, keepdims=True) + eps)
    if gate is not None:
        y = y * mx.sigmoid(gate.astype(mx.float32))
    return (y * weight.astype(mx.float32)).astype(x.dtype)


class Linear:
    """A bias-free matrix."""

    def __init__(self, weight):
        self.weight = weight

    def __call__(self, x):
        return x @ self.weight.T


class ExpertLinear(Linear):
    """All experts of one projection stacked as [experts, out, in]."""

    def __call__(self, x, indices, ordered):
        return mx.gather_mm(
            x, self.weight.swapaxes(-1, -2), rhs_indices=indices, sorted_indices=ordered
        )


class MLP:
    def __init__(self, take, prefix):
        self.gate, self.up, self.down = (
            Linear(take(f"{prefix}.{n}_proj.weight")) for n in ("gate", "up", "down")
        )

    def __call__(self, x):
        return self.down(nn.silu(self.gate(x)) * self.up(x))


class MoE:
    def __init__(self, take, prefix, c):
        self.c = c
        self.router = take(prefix + ".gate.weight").astype(mx.float32)
        self.bias = take(prefix + ".gate.expert_bias").astype(mx.float32)
        self.gate, self.up, self.down = (
            ExpertLinear(
                mx.stack(
                    [take(f"{prefix}.experts.{e}.{n}_proj.weight") for e in range(c["num_experts"])]
                )
            )
            for n in ("gate", "up", "down")
        )
        self.shared = MLP(take, prefix + ".shared_experts")

    def route(self, x):
        c = self.c
        scores = mx.sigmoid(x.astype(mx.float32) @ self.router.T)
        grouped = (scores + self.bias).reshape(len(x), c["n_group"], -1)
        best = mx.topk(grouped, 2, axis=-1).sum(-1)
        dropped = mx.argpartition(best, c["n_group"] - c["topk_group"], axis=-1)[
            :, : c["n_group"] - c["topk_group"]
        ]
        grouped = mx.put_along_axis(grouped, dropped[..., None], mx.array(-mx.inf), axis=1)
        k = c["num_experts_per_tok"]
        ids = mx.argpartition(-grouped.reshape(len(x), -1), k - 1, axis=-1)[:, :k]
        weights = mx.take_along_axis(scores, ids, axis=-1)
        if c["norm_topk_prob"]:
            weights = weights / mx.maximum(weights.sum(-1, keepdims=True), 1e-20)
        return ids, weights * c["routed_scaling_factor"]

    def __call__(self, x):
        ids, weights = self.route(x)
        n, k = ids.shape
        flat = ids.flatten()
        # Group rows by expert so each weight matrix is visited once.
        ordered = n > 1
        if ordered:
            order = mx.argsort(flat)
            rows, flat = x[order // k], flat[order]
        else:
            rows = mx.broadcast_to(x, (k, x.shape[-1]))
        rows = rows[:, None]
        h = nn.silu(self.gate(rows, flat, ordered)) * self.up(rows, flat, ordered)
        h = self.down(h, flat, ordered)[:, 0]
        if ordered:
            h = h[mx.argsort(order)]
        h = (h.reshape(n, k, -1).astype(mx.float32) * weights[..., None]).sum(1)
        return self.shared(x) + h.astype(x.dtype)


def append_rows(past, k, v, offset, step):
    """Write key/value rows at offset, in place when they fit.

    Capacity doubles when it has to grow. MLX keeps freed buffers for reuse by
    requests of a similar size, so growing in small increments would leave a
    long trail of buffers that nothing can reuse.
    """
    end = offset + k.shape[2]
    if past is None or end > past[0].shape[2]:
        size = -(-max(end, 2 * offset) // step) * step
        grown = []
        for i, new in enumerate((k, v)):
            rows = mx.zeros((*new.shape[:2], size, new.shape[3]), new.dtype)
            if offset:
                rows[:, :, :offset] = past[i][:, :, :offset]
            grown.append(rows)
        past = grown
    past[0][:, :, offset:end] = k
    past[1][:, :, offset:end] = v
    return past


class MLA:
    """Latent attention with an append-only key/value buffer."""

    grow = 1024

    def __init__(self, take, prefix, c):
        self.c = c
        for name in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "g_proj", "dense"):
            setattr(self, name, Linear(take(f"{prefix}.{name}.weight")))
        self.q_norm = take(prefix + ".q_a_layernorm.weight")
        self.kv_norm = take(prefix + ".kv_a_layernorm.weight")

    def rope(self, x, offset):
        # Keys and queries share one layout, so the pair order does not matter.
        dim = self.c["qk_rope_head_dim"]
        y = mx.fast.rope(
            x.astype(mx.float32), dim, traditional=True, base=self.c["rope_theta"],
            scale=1.0, offset=offset,
        )
        return y.astype(x.dtype)

    def __call__(self, x, offset, past):
        c, n, heads = self.c, len(x), self.c["num_attention_heads"]
        nope, rope = c["qk_nope_head_dim"], c["qk_rope_head_dim"]
        q = self.q_b_proj(rms_norm(self.q_a_proj(x), self.q_norm, c["rms_norm_eps"]))
        q = q.reshape(1, n, heads, -1).transpose(0, 2, 1, 3)
        latent = self.kv_a_proj_with_mqa(x)
        latent, kr = latent[:, : c["kv_lora_rank"]], latent[:, c["kv_lora_rank"] :]
        kv = self.kv_b_proj(rms_norm(latent, self.kv_norm, c["rms_norm_eps"]))
        kv = kv.reshape(1, n, heads, -1).transpose(0, 2, 1, 3)
        q = mx.concatenate([q[..., :nope], self.rope(q[..., nope:], offset)], -1)
        kr = mx.broadcast_to(self.rope(kr[None, None], offset), (1, heads, n, rope))
        k = mx.concatenate([kv[..., :nope], kr], -1)
        past = append_rows(past, k, kv[..., nope:], offset, self.grow)
        end = offset + n
        mask = None
        if n > 1:
            mask = mx.arange(end)[None] <= mx.arange(offset, end)[:, None]
        out = mx.fast.scaled_dot_product_attention(
            q, past[0][:, :, :end], past[1][:, :, :end], scale=(nope + rope) ** -0.5, mask=mask
        )[0].transpose(1, 0, 2)
        gate = mx.sigmoid(self.g_proj(x).astype(mx.float32)).astype(x.dtype)
        return self.dense((out * gate[..., None]).reshape(n, -1)), past


@mx.compile
def _kda_step(state, decay, beta, q, k, v):
    state = state * decay[:, :, None]
    delta = (v - (k[:, None] @ state)[:, 0]) * beta[:, None]
    state = state + k[:, :, None] * delta[:, None]
    return state, (q[:, None] @ state)[:, 0]


class KDA:
    """Gated delta recurrence, causal direction only."""

    def __init__(self, take, prefix, c):
        self.c = c
        for name in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj", "o_proj"):
            setattr(self, name, Linear(take(f"{prefix}.{name}.weight")))
        self.b_proj = Linear(take(prefix + ".b_proj.weight"))
        self.conv = mx.stack(
            [take(f"{prefix}.{n}_conv1d.weight")[:, 0] for n in "qkv"]
        ).astype(mx.float32)
        self.rate = mx.exp(take(prefix + ".A_log").astype(mx.float32))[:, None]
        self.dt_bias = take(prefix + ".dt_bias").astype(mx.float32)
        self.o_norm = take(prefix + ".o_norm.weight")

    def __call__(self, x, offset, past):
        c, n = self.c, len(x)
        heads, dim, width = c["num_attention_heads"], c["head_dim"], c["short_conv_kernel_size"] - 1
        raw = mx.stack([self.q_proj(x), self.k_proj(x), self.v_proj(x)])
        if past is None:
            state = mx.zeros((heads, dim, dim), mx.float32)
            prefix = mx.zeros((3, width, raw.shape[-1]), raw.dtype)
        else:
            state, prefix = past
        history = mx.concatenate([prefix, raw], axis=1)
        wide = history.astype(mx.float32)
        values = sum(wide[:, j : j + n] * self.conv[:, None, :, j] for j in range(width + 1))
        # The reference rounds the convolved projections to BF16 first.
        qkv = nn.silu(values).astype(x.dtype).astype(mx.float32).reshape(3, n, heads, dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * mx.rsqrt(mx.square(q).sum(-1, keepdims=True) + 1e-6) / math.sqrt(dim)
        k = k * mx.rsqrt(mx.square(k).sum(-1, keepdims=True) + 1e-6)
        logits = (self.f_proj(x).astype(mx.float32) + self.dt_bias).reshape(n, heads, dim)
        decay = mx.exp(c["kda_lower_bound"] * mx.sigmoid(self.rate * logits))
        beta = mx.sigmoid(self.b_proj(x).astype(mx.float32))
        outputs = []
        for i in range(n):
            state, out = _kda_step(state, decay[i], beta[i], q[i], k[i], v[i])
            outputs.append(out)
        out = rms_norm(
            mx.stack(outputs).astype(x.dtype), self.o_norm, c["rms_norm_eps"],
            gate=self.g_proj(x).reshape(n, heads, dim),
        )
        return self.o_proj(out.reshape(n, -1)), (state, history[:, -width:])


class Layer:
    def __init__(self, take, prefix, c, index):
        self.eps = c["rms_norm_eps"]
        attention = KDA if (index + 1) % c["layer_group_size"] else MLA
        self.attention = attention(take, prefix + ".attention", c)
        self.norm1 = take(prefix + ".input_layernorm.weight")
        self.norm2 = take(prefix + ".post_attention_layernorm.weight")
        dense = index < c["first_k_dense_replace"]
        self.mlp = MLP(take, prefix + ".mlp") if dense else MoE(take, prefix + ".mlp", c)

    def __call__(self, x, offset, past):
        out, past = self.attention(rms_norm(x, self.norm1, self.eps), offset, past)
        x = x + out
        return x + self.mlp(rms_norm(x, self.norm2, self.eps)), past


class TextModel:
    def __init__(self, take, c):
        self.c = c
        prefix = "thinker.language_model."
        self.embeddings = take(prefix + "model.word_embeddings.weight")
        self.layers = []
        for i in range(c["num_hidden_layers"]):
            self.layers.append(Layer(take, f"{prefix}model.layers.{i}", c, i))
            mx.eval(tree_arrays(self.layers[-1]))
        self.norm = take(prefix + "model.norm.weight")
        self.head = Linear(take(prefix + "lm_head.weight"))
        ids = mx.arange(c["vocab_size"])
        self.illegal = (ids == c["mask_token_id"]) | (ids >= c["self_spec_config"]["valid_vocab_size"])
        mx.eval(self.embeddings, self.norm, self.head.weight, self.illegal)

    def __call__(self, x, offset, states):
        """Advance the recurrent and attention states. Return hidden rows."""
        for i, layer in enumerate(self.layers):
            x, states[i] = layer(x, offset, states[i])
        return x

    def logits(self, x):
        scores = self.head(rms_norm(x, self.norm, self.c["rms_norm_eps"])).astype(mx.float32)
        return mx.where(self.illegal, -mx.inf, scores)


def tree_arrays(node):
    """Collect every array below a plain Python layer object."""
    if isinstance(node, mx.array):
        return [node]
    if isinstance(node, (list, tuple)):
        return [a for child in node for a in tree_arrays(child)]
    if hasattr(node, "__dict__"):
        return [a for child in vars(node).values() for a in tree_arrays(child)]
    return []


class AudioEncoder:
    """CNN front end, windowed transformer and projector for 400 ms chunks."""

    def __init__(self, take, c):
        self.c = c
        p = "thinker.audio_encoder."
        self.convs = [
            (take(f"{p}conv{i}.weight").transpose(0, 2, 3, 1), take(f"{p}conv{i}.bias"))
            for i in (1, 2, 3)
        ]
        self.conv_out = take(p + "conv_out.weight")
        self.layers = [
            {
                n: (take(f"{p}layers.{i}.{n}.weight"), take(f"{p}layers.{i}.{n}.bias"))
                for n in (
                    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj",
                    "self_attn_layer_norm", "final_layer_norm", "fc1", "fc2",
                )
            }
            for i in range(c["encoder_layers"])
        ]
        self.norm = take(p + "layer_norm.weight"), take(p + "layer_norm.bias")
        p = "thinker.multi_modal_projector.projector."
        self.projector = [(take(f"{p}{i}.weight"), take(f"{p}{i}.bias")) for i in (0, 2)]
        half = c["d_model"] // 2
        freq = mx.exp(mx.arange(half, dtype=mx.float32) * (-math.log(10000) / (half - 1)))
        steps = (2 * c["n_window"] + 7) // 8
        angle = mx.arange(steps, dtype=mx.float32)[:, None] * freq
        self.positions = mx.concatenate([mx.sin(angle), mx.cos(angle)], -1).astype(self.conv_out.dtype)
        self.dtype = self.conv_out.dtype
        mx.eval(self.convs, self.conv_out, self.layers, self.norm, self.projector, self.positions)
        self.encode = mx.compile(self._encode)

    @staticmethod
    def affine(x, w):
        return x @ w[0].T + w[1]

    def _encode(self, mel, previous):
        """mel [bins, frames], previous [5 * chunks, width] -> new CNN rows, embeddings."""
        x = mel.astype(self.dtype)[None, :, :, None]
        for weight, bias in self.convs:
            x = nn.gelu(mx.conv2d(x, weight, stride=2, padding=1) + bias)
        x = x[0].transpose(1, 2, 0)
        x = x.reshape(len(x), -1) @ self.conv_out.T
        current = (x + self.positions)[:5]
        x = mx.concatenate([previous, current])
        n, heads = len(x), self.c["encoder_attention_heads"]
        for w in self.layers:
            h = mx.fast.layer_norm(x, *w["self_attn_layer_norm"], 1e-5)
            q, k, v = (
                self.affine(h, w[f"self_attn.{s}_proj"]).reshape(1, n, heads, -1).transpose(0, 2, 1, 3)
                for s in "qkv"
            )
            h = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
            x = x + self.affine(h[0].transpose(1, 0, 2).reshape(n, -1), w["self_attn.out_proj"])
            h = mx.fast.layer_norm(x, *w["final_layer_norm"], 1e-5)
            x = x + self.affine(nn.gelu(self.affine(h, w["fc1"])), w["fc2"])
        x = mx.fast.layer_norm(x, *self.norm, 1e-5)[-5:]
        return current, self.affine(nn.gelu(self.affine(x, self.projector[0])), self.projector[1])

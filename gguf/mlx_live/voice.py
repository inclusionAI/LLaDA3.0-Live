"""Streaming Talker, temporal predictor and causal waveform decoder."""
import json

import gguf
import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

F = mx.float16
Q = gguf.GGMLQuantizationType



def reblock(w):
    # GGML packs columns j and j+16 in each byte. MLX consumes consecutive nibbles.
    a = w.reshape(w.shape[0], -1, 18)
    scales = a[:, :, :2].copy().view("<f2").reshape(a.shape[:2])
    d = a[:, :, 2:]
    q = np.concatenate(
        [
            (d[:, :, ::2] & 15) | (d[:, :, 1::2] << 4),
            (d[:, :, ::2] >> 4) | (d[:, :, 1::2] & 240),
        ],
        -1,
    )
    return (
        mx.array(q.copy().view("<u4").reshape(len(a), -1)),
        mx.array(scales),
        mx.array(scales * -8.0),
    )


def load(path):
    r = gguf.GGUFReader(path)
    names = json.loads(r.get_field("llada_live.keys").contents())
    field = r.get_field("llada_live.talker_profile")
    if (r.get_field("general.architecture").contents() != "llada3_live_talker"
            or not field or field.contents() not in ("Q4_0", "Q4_0_MTP", "Q8_0")):
        raise ValueError("Expected Live Q4_0, Q4_0_MTP or Q8_0 Talker")
    table = None
    w = {}
    dec = {}
    for t in r.tensors:
        key = names[t.name]
        name = key.removeprefix("talker.")
        data = t.data
        if t.tensor_type == Q.Q4_0:
            w[name] = reblock(data)
            continue
        if t.tensor_type == Q.Q8_0:
            if name == "model.text_embedding.weight":
                table = data
            else:
                blocks = data.reshape(len(data), -1, 34)
                scales = blocks[:, :, :2].copy().view("<f2").reshape(blocks.shape[:2])
                q = (blocks[:, :, 2:] ^ 128).copy().view("<u4").reshape(len(data), -1)
                w[name] = mx.array(q), mx.array(scales), mx.array(-128 * scales)
            continue
        if t.tensor_type == Q.BF16:
            # Convert via float32 to avoid an extra rounding of the quantized matrices.
            arr = (
                (data.view(np.uint16).astype(np.uint32) << 16)
                .view(np.float32)
                .reshape(tuple(t.shape[::-1]))
            )
        else:
            if t.tensor_type != Q.F32:
                raise ValueError(f"Unexpected type for {name}")
            arr = data
        if key.startswith("speech_decoder."):
            # Reference speech decoder loads through BF16 before inference.
            u = arr.view(np.uint32)
            arr = ((u + 0x7FFF + ((u >> 16) & 1)) & np.uint32(0xFFFF0000)).view(
                np.float32
            )
            dec[key[15:]] = arr
        else:
            w[name] = mx.array(arr.astype(np.float16))
    for group, n in [("rvq_first", 1), ("rvq_rest", 15)]:
        tables = []
        for i in range(n):
            k = f"quantizer.{group}.vq.layers.{i}._codebook."
            tables.append(
                dec.pop(k + "embedding_sum")
                / np.maximum(dec.pop(k + "cluster_usage")[:, None], 1e-5)
            )
        dec[group] = np.concatenate(tables)
    for k, a in dec.items():
        if k.endswith(".weight") and a.ndim == 3:
            a = a.transpose(0, 2, 1)
            if k.startswith("upsample.") and ".0.conv." in k or ".block.1.conv." in k:
                a = a.reshape(len(a), -1)
        if k.endswith(".alpha"):
            a = np.exp(a)
        if k.endswith(".beta"):
            a = np.exp(-a)
        dec[k] = mx.array(np.ascontiguousarray(a, dtype=np.float16))
    return w, dec, table


def cat(xs, dim=-1):
    return mx.concatenate(xs, axis=dim)


def silu(x):
    return x * mx.sigmoid(x)


def mat(w, x, k, b=False):
    a = w[k + ".weight"]
    if isinstance(a, tuple):
        z = mx.quantized_matmul(
            x, *a, group_size=32, bits=a[0].shape[-1] // a[1].shape[-1]
        )
    else:
        z = x @ a.T
    return z + w[k + ".bias"] if b else z


def norm(w, x, k, eps=1e-6):
    return mx.fast.rms_norm(x, w[k + ".weight"], eps)


def rot(x, cs, interleaved=False):
    c, s = cs
    if interleaved:
        a, b = x[..., ::2], x[..., 1::2]
        return mx.stack([a * c - b * s, a * s + b * c], -1).reshape(x.shape)
    a, b = mx.split(x, 2, -1)
    return cat([a * c - b * s, a * s + b * c])


def rope(pos, dim, theta):
    a = pos.reshape(1, 1, -1, 1).astype(mx.float32) * (
        theta ** (-mx.arange(0, dim, 2, dtype=mx.float32) / dim)
    )
    return mx.cos(a).astype(F), mx.sin(a).astype(F)


def attend(q, k, v, mask):
    y = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=q.shape[-1] ** -0.5, mask=mask
    )
    return y.transpose(0, 2, 1, 3).reshape(1, q.shape[2], -1)


def extend(k, v, old):
    if old:
        k = cat([old[0][:, :, 1:, :], k], 2)
        v = cat([old[1][:, :, 1:, :], v], 2)
    return k, v


def attn(w, x, p, cs, mask, old, decoder=False):
    dim, heads, eps = (64, 16, 1e-5) if decoder else (128, 8, 1e-6)
    t = x.shape[1]
    a = p + ".self_attn."
    z = norm(w, x, p + ".input_layernorm", eps)
    q = mat(w, z, a + "q_proj").reshape(1, t, 16, dim)
    k = mat(w, z, a + "k_proj").reshape(1, t, heads, dim)
    v = mat(w, z, a + "v_proj").reshape(1, t, heads, dim).swapaxes(1, 2)
    if not decoder:
        q, k = norm(w, q, a + "q_norm"), norm(w, k, a + "k_norm")
    q, k = rot(q.swapaxes(1, 2), cs), rot(k.swapaxes(1, 2), cs)
    k, v = extend(k, v, old)
    z = mat(w, attend(q, k, v, mask), a + "o_proj")
    if decoder:
        z = z * w[p + ".self_attn_layer_scale.scale"]
    x = x + z
    z = norm(w, x, p + ".post_attention_layernorm", eps)
    m = p + ".mlp."
    z = mat(
        w, silu(mat(w, z, m + "gate_proj")) * mat(w, z, m + "up_proj"), m + "down_proj"
    )
    if decoder:
        z = z * w[p + ".mlp_layer_scale.scale"]
    return x + z, k, v


def temporal(w, h, i, code, extra, cs, mask, old):
    p = f"mtp.shared.{i}." if i < 4 else f"mtp.residual.{i - 4}."
    e = mx.zeros_like(h) if code is None else w[p + "embedding.weight"][code]
    if extra is not None:
        e = e + extra
    h = h + mat(
        w, cat([norm(w, e, p + "e_norm"), norm(w, h, p + "h_norm")]), p + "merge"
    )
    a = p + "attn."
    q, k, v, g = mx.split(
        mat(w, norm(w, h, p + "attn_norm"), a + "qkvg"), [2048, 3072, 4096], -1
    )
    t = h.shape[1]
    q = norm(w, q.reshape(1, t, 16, 128), a + "q_norm").swapaxes(1, 2)
    k = norm(w, k.reshape(1, t, 8, 128), a + "k_norm").swapaxes(1, 2)
    v = v.reshape(1, t, 8, 128).swapaxes(1, 2)
    q, k = rot(q, cs, True), rot(k, cs, True)
    k, v = extend(k, v, old)
    h = h + mat(w, attend(q, k, v, mask) * mx.sigmoid(g), a + "out")
    z = norm(w, h, p + "ffn_norm")
    return (
        h + mat(w, silu(mat(w, z, p + "gate")) * mat(w, z, p + "up"), p + "down"),
        k,
        v,
    )


def mask_last(pos, n):
    return (
        mx.where(mx.arange(n) >= n - 1 - pos, 0.0, -1e4).astype(F).reshape(1, 1, 1, n)
    )


def pad_state(states, capacity):
    return [mx.pad(t, [(0, 0), (0, 0), (capacity - t.shape[2], 0), (0, 0)]) for t in states]


def top(x, k):
    idx = mx.argpartition(-x, k - 1, axis=-1)[..., :k]
    vals = mx.take_along_axis(x, idx, -1)
    order = mx.argsort(-vals, axis=-1)
    return mx.take_along_axis(vals, order, -1), mx.take_along_axis(idx, order, -1)


def wave_init():
    return (
        [mx.zeros((1, 16, 72, 64), F) for _ in range(16)]
        + [mx.zeros((1, 2, 512), F)]
        + [mx.zeros((1, 6, 1024), F) for _ in range(3)]
        + [mx.zeros((1, n, c), F) for c in [768, 384, 192, 96] for n in [6, 18, 54]]
        + [mx.zeros((1, 6, 96), F)]
        + [mx.zeros((1, n, 768 >> i), F) for i, n in enumerate([8, 5, 4, 3])]
    )


def wave(w, codes, frame, states):
    kv = []
    convs = []
    overlaps = []

    def conv(x, p, d=1):
        return mx.conv1d(x, w[p + ".weight"], dilation=d) + w[p + ".bias"]

    def causal(x, p, d=1, depth=False):
        history = states[16 + len(convs)]
        y = cat([history, x], 1)
        convs.append(y[:, -history.shape[1] :, :])
        if depth:
            kernel = w[p + ".weight"][:, :, 0]
            return (
                sum(
                    y[:, i : i + x.shape[1], :] * kernel[:, i]
                    for i in range(kernel.shape[1])
                )
                + w[p + ".bias"]
            )
        return conv(y, p, d)

    def snake(x, p):
        return x + mx.square(mx.sin(x * w[p + ".alpha"])) * w[p + ".beta"]

    def up(x, p, rate, idx=None):
        # Scatter each input into its output phases by GEMM and add just the overlap.
        bias = w[p + ".bias"]
        a = (x @ w[p + ".weight"]).reshape(1, x.shape[1], -1, len(bias))
        if idx is None:
            return a.reshape(1, -1, len(bias)) + bias
        left, right = mx.split(a, 2, axis=2)
        overlaps.append(right[:, -1])
        prev = cat([states[33 + idx][:, None], right[:, :-1]], 1)
        return (left + prev).reshape(1, -1, len(bias)) + bias

    first = w["rvq_first"][codes[:, :, :1].squeeze(-1)]
    rest = (
        w["rvq_rest"][codes[:, :, 1:] + mx.arange(15) * 2048]
        .astype(mx.float32)
        .sum(2)
        .astype(F)
    )
    x = first @ w["quantizer.rvq_first.output_proj.weight"][:, 0, :].T
    x = x + rest @ w["quantizer.rvq_rest.output_proj.weight"][:, 0, :].T
    x = mat(w, causal(x, "pre_conv.conv"), "pre_transformer.input_proj", True)
    cs = rope(frame, 64, 10000.0)
    mask = mask_last(frame, 72)
    for i in range(8):
        x, k, v = attn(
            w,
            x,
            f"pre_transformer.layers.{i}",
            cs,
            mask,
            states[2 * i : 2 * i + 2],
            True,
        )
        kv.extend([k, v])
    x = mat(
        w, norm(w, x, "pre_transformer.norm", 1e-5), "pre_transformer.output_proj", True
    )
    for i in range(2):
        p = f"upsample.{i}."
        x = up(x, p + "0.conv", 2)
        p += "1."
        z = causal(x, p + "dwconv.conv", depth=True)
        z = mx.fast.layer_norm(z, w[p + "norm.weight"], w[p + "norm.bias"], 1e-6)
        a = mat(w, z, p + "pwconv1", True)
        x = (
            x
            + mat(
                w, 0.5 * a * (1 + mx.erf(a * 0.7071067811865476)), p + "pwconv2", True
            )
            * w[p + "gamma"]
        )
    x = causal(x, "decoder.0.conv")
    for i, r in enumerate([8, 5, 4, 3]):
        p = f"decoder.{i + 1}.block."
        x = up(snake(x, p + "0"), p + "1.conv", r, i)
        for j, d in enumerate([1, 3, 9]):
            a = p + str(j + 2) + "."
            z = causal(snake(x, a + "act1"), a + "conv1.conv", d)
            x = x + conv(snake(z, a + "act2"), a + "conv2.conv")
    y = causal(snake(x, "decoder.5"), "decoder.6.conv")
    return mx.clip(y.reshape(-1).astype(mx.float32), -1, 1), kv + convs + overlaps


def run_main(w, x, pos, cache):
    pre = not cache
    cs = rope(pos, 128, 1e6)
    mask = (
        mx.where(pos[:, None] >= pos[None, :], 0.0, -1e4).astype(F)
        if pre
        else mask_last(pos, cache[0].shape[2])
    )
    result = []
    for i in range(28):
        x, k, v = attn(
            w, x, "model.layers." + str(i), cs, mask, cache[2 * i : 2 * i + 2]
        )
        result.extend([k, v])
    h = norm(w, x, "model.norm")
    return h, mat(w, h, "codec_head").astype(mx.float32), result


def mtp(w, hidden, code, detail, pos, cache, noise):
    pre = not cache
    cs = rope(pos, 128, 1e6)
    mask = (
        mx.where(pos[:, None] >= pos[None, :], 0.0, -1e4).astype(F)
        if pre
        else mask_last(pos, cache[0].shape[2])
    )
    h = mat(w, hidden, "mtp.hidden_projection")
    extra = None if pre else mat(w, detail, "mtp.detail_projection")
    codes = [code]
    result = []
    if not pre:
        fb = w["model.codec_embedding.weight"][code].astype(mx.float32)
    for i in range(19):
        h, k, v = temporal(
            w, h, i, code, extra if i == 0 else None, cs, mask, cache[2 * i : 2 * i + 2]
        )
        result.extend([k, v])
        if i >= 4 and not pre:
            j = i - 4
            z = norm(w, h, f"mtp.residual.{j}.final_norm")
            logits = mat(w, z, f"mtp.heads.{j}").astype(mx.float32)
            vals, idx = top(logits, 50)
            s = mx.argmax(vals / 0.7 + noise[:, j : j + 1, :], axis=-1, keepdims=True)
            code = mx.take_along_axis(idx, s, -1).squeeze(-1)
            codes.append(code)
            fb = fb + w[f"feedback.embeddings.{j}.weight"][code]
    if pre:
        return result
    return mx.stack(codes, -1), fb.astype(F), mx.zeros_like(detail), result


class Voice:
    def __init__(self, path, capacity=256, speaker="llada_female", language="chinese"):
        self.capacity = capacity
        self.w, self.dec, self.table = load(path)
        self.tok = Tokenizer.from_file(str(path.parent / "tokenizer.json"))
        self.cfg = json.loads((path.parent / "config.json").read_text())
        if self.cfg["feedback_codebooks"] != 16 or self.table is None or capacity < 16:
            raise ValueError("Expected Live Talker and at least 16 audio positions")
        self.warm(speaker, language)
        self.frame = mx.compile(lambda x, f, a, s, n, st: one_frame(self, x, f, a, s, n, st))

    def emb(self, ids):
        # Only gather the requested rows of the Q8_0 text table.
        rows = self.table[ids].reshape(len(ids), -1, 34)
        s = mx.array(rows[:, :, :2].copy().view(np.float16))
        y = mx.array(rows[:, :, 2:].view(np.int8)).astype(F) * s
        h = y.reshape(1, len(ids), -1)
        a = mat(self.w, h, "text_projection.linear_fc1", True)
        return mat(self.w, silu(a), "text_projection.linear_fc2", True)

    def warm(self, speaker, language):
        role = self.tok.encode("<|im_start|>assistant\n", add_special_tokens=False).ids
        s = self.cfg["talker_config"]
        start, end, pad = mx.split(self.emb([151672, 151673, 151671]), 3, axis=1)
        codec = self.w["model.codec_embedding.weight"]
        ids = [
            s["codec_think_id"],
            s["codec_think_bos_id"],
            s["codec_language_id"][language],
            s["codec_think_eos_id"],
            self.cfg["speakers"][speaker]["id"],
        ]
        header = cat(
            [
                self.emb(role),
                codec[mx.array(ids)][None] + pad,
                codec[s["codec_pad_id"]] + start,
            ],
            1,
        )
        self.plen = header.shape[1]
        pos = mx.arange(self.plen)
        h, _, kc = run_main(self.w, header, pos, [])
        mc = mtp(self.w, h, None, None, pos, [], None)
        self.eos, self.pad = end, pad
        self.pref = (
            pad_state(kc, self.capacity),
            pad_state(mc, self.capacity),
            codec[s["codec_bos_id"]].reshape(1, 1, -1),
            mx.zeros((1, 1, 2048), F),
            wave_init(),
        )
        mx.eval(self.pref, self.eos, self.pad)


def one_frame(v, x, frame, allow, seen, rng, cache):
    kc, mc, fb, detail, state = cache
    pos = frame + v.plen
    h, logits, kc = run_main(v.w, fb + x, pos, kc)
    z = mx.where(seen, mx.where(logits < 0, logits * 1.05, logits / 1.05), logits)
    cols = mx.arange(3072)
    z = mx.where((cols < 2048) | ((cols == 2150) & allow), z, -1e9)
    vals, ids = top(z / 0.7, 30)
    probs = mx.softmax(vals, axis=-1)
    keep = mx.cumsum(probs, axis=-1) - probs <= 0.90
    choice = mx.argmax(mx.where(keep, vals + rng[:, 0:1, :30], -1e9), -1, keepdims=True)
    c = mx.take_along_axis(ids, choice, -1).squeeze(-1)
    seen = seen | (cols == c[..., None])
    # Do not read beyond a codebook on the discarded EOS frame.
    full, fb, detail, mc = mtp(
        v.w, h, mx.minimum(c, 2047), detail, pos, mc, rng[:, 1:, :]
    )
    y, state = wave(v.dec, full, frame, state)
    return y, full, c, seen, (kc, mc, fb, detail, state)


class Stream:
    def __init__(self, v, seed=43):
        self.v = v
        self.cache = v.pref
        self.seen = mx.zeros((1, 1, 3072), mx.bool_)
        self.rng = np.random.default_rng(seed)
        self.ids = []
        self.i = 0
        self.end = False
        self.done = False

    def add(self, text, end):
        if text:
            new = self.v.tok.encode(text, add_special_tokens=False).ids
            if len(self.ids) < 4 <= len(self.ids) + len(new):
                new.insert(4 - len(self.ids), 151671)
            self.ids += new
        self.end |= end

    def ready(self):
        return not self.done and (self.i < len(self.ids) or self.end)

    def tick(self):
        i = self.i
        v = self.v
        if i >= v.capacity - v.plen:
            raise RuntimeError("Talker KV limit, increase --voice-context")
        x = (
            v.emb([self.ids[i]])
            if i < len(self.ids)
            else v.eos
            if i == len(self.ids)
            else v.pad
        )
        noise = -np.log(
            -np.log(np.clip(self.rng.random((1, 16, 50), dtype="f"), 1e-6, 0.999999))
        )
        y, _, c, self.seen, self.cache = v.frame(
            x,
            mx.array([i], mx.int32),
            mx.array([i >= len(self.ids) and i >= 2]),
            self.seen,
            mx.array(noise),
            self.cache,
        )
        mx.eval(y, c, self.seen, self.cache)
        self.i += 1
        self.done = c.item() == 2150
        if self.done:
            return
        return np.asarray(y).reshape(-1).copy()

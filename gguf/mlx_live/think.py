"""Live AR Thinker on MLX. Shapes follow the released BailingMoE3 checkpoint."""
import json
from time import perf_counter as now

import mlx.core as mx
import numpy as np
from duplex_common import MAX_DUPLEX_TOKENS, Tok, log_mel

from duplex_protocol import DuplexProtocol
from system_prompt import session_prompt
from .experts import route, project

F = mx.float16
P = mx.float32


def load(path):
    w = {}
    with np.load(path, allow_pickle=False) as src:
        for name in src.files:
            x = src[name]
            if name.endswith(".q"):
                x = x.view("<u4")
            # Gather only requested text embeddings onto the GPU.
            w[name] = x if name.startswith("word_embeddings.weight.") else mx.array(x)
        if w["word_embeddings.weight.q"].shape != (157248, 384):
            raise ValueError("Unexpected Live cache, rerun prepare.py")

        def fuse(keys, output):
            for suffix in [".weight.q", ".weight.s", ".weight.b", ".bias"]:
                if keys[0] + suffix in w:
                    w[output + suffix] = mx.concatenate(
                        [w.pop(k + suffix) for k in keys], 0
                    )
                    mx.eval(w[output + suffix])

        for i in range(32):
            a = f"audio_encoder.layers.{i}.self_attn."
            fuse([a + c + "_proj" for c in "qkv"], a + "qkv")
        for i in range(24):
            a = f"layers.{i}.attention."
            if i % 4 != 3:
                fuse([a + c + "_proj" for c in "qkvfg"], a + "qkvfg")
            a = f"layers.{i}.mlp." + ("shared_experts." if i else "")
            fuse([a + "gate_proj", a + "up_proj"], a + "gu")
        mx.clear_cache()
    return w


def lin(w, x, k):
    a = k + ".weight"
    if a in w:
        return x @ w[a].T + w[k + ".bias"] if k + ".bias" in w else x @ w[a].T
    y = mx.quantized_matmul(
        x,
        w[a + ".q"],
        w[a + ".s"],
        w[a + ".b"],
        bits=32 * w[a + ".q"].shape[-1] // x.shape[-1],
        group_size=64,
    )
    if k + ".bias" in w:
        y = y + w[k + ".bias"]
    return y


def gelu(x):
    return x * 0.5 * (1 + mx.erf(x * 0.707106781))


def ln(w, x, k):
    return mx.fast.layer_norm(x, w[k + ".weight"], w[k + ".bias"], 1e-5)


def norm(w, x, k):
    return mx.fast.rms_norm(x, w[k + ".weight"], 1e-6)


def spec(x):
    return mx.array(log_mel(x).astype("f2"))[None, :, :, None]


def cnn(w, x):
    a = "audio_encoder."
    for i in range(1, 4):
        p = a + "conv" + str(i)
        x = gelu(
            mx.conv2d(x, w[p + ".weight"].transpose(0, 2, 3, 1), stride=2, padding=1)
            + w[p + ".bias"]
        )
    x = lin(w, x.transpose(0, 2, 3, 1).reshape(5, -1), a + "conv_out")
    return x


def window(w, hist, mask, length):
    a = "audio_encoder."

    ang = mx.arange(5)[:, None] * mx.exp(mx.arange(640) * (-np.log(10000.0) / 639))
    x = hist[-length:] + mx.tile(
        mx.concatenate([mx.sin(ang), mx.cos(ang)], -1).astype(F), (length // 5, 1)
    )
    for i in range(32):
        p = a + f"layers.{i}."
        y = ln(w, x, p + "self_attn_layer_norm")
        q, k, v = (
            lin(w, y, p + "self_attn.qkv")
            .reshape(1, length, 3, 20, 64)
            .transpose(2, 0, 3, 1, 4)
        )
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)
        x = x + lin(w, y.swapaxes(1, 2).reshape(length, -1), p + "self_attn.out_proj")
        x = x + lin(
            w, gelu(lin(w, ln(w, x, p + "final_layer_norm"), p + "fc1")), p + "fc2"
        )
    x = ln(w, x[-5:], a + "layer_norm")
    p = "multi_modal_projector.projector."
    return lin(w, gelu(lin(w, x, p + "0")), p + "2")


scan = mx.fast.metal_kernel(
    name="live_kda",
    input_names=["q", "k", "v", "decay", "beta", "state"],
    output_names=["y", "next_state"],
    source="""
    uint z=thread_position_in_grid.x;
    uint h=z/4096, c=(z/32)%128, j=z%32;
    float4 s=float4(state[z*4],state[z*4+1],state[z*4+2],state[z*4+3]);
    for(uint t=0;t<T;++t){
        uint base=(t*16+h)*128;
        uint a=base+j*4;
        s*=float4(decay[a],decay[a+1],decay[a+2],decay[a+3]);
        float4 K=float4(k[a],k[a+1],k[a+2],k[a+3]);
        float4 Q=float4(q[a],q[a+1],q[a+2],q[a+3]);
        float d=(v[base+c]-simd_sum(dot(s,K)))*beta[t*16+h];
        s+=K*d;
        float out=simd_sum(dot(s,Q));
        if(j==0)y[base+c]=out;
    }
    next_state[z*4]=s.x;next_state[z*4+1]=s.y;
    next_state[z*4+2]=s.z;next_state[z*4+3]=s.w;
""",
)


def kda(w, x, p, past):
    t = x.shape[0]
    state, hist = past
    packed = lin(w, x, p + "qkvfg").reshape(t, 5, 2048)
    raw = packed[:, :3].swapaxes(0, 1)
    hist = mx.concatenate([hist, raw], 1)
    weight = mx.stack([w[p + c + "_conv1d.weight"][:, 0] for c in "qkv"]).astype(P)
    z = sum(hist[:, j : j + t].astype(P) * weight[:, None, :, j] for j in range(4))
    q, k, v = (z * mx.sigmoid(z)).astype(F).astype(P).reshape(3, t, 16, 128)
    q = q * mx.rsqrt((q * q).sum(-1, keepdims=True) + 1e-6) * (128**-0.5)
    k = k * mx.rsqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    d = (packed[:, 3].astype(P) + w[p + "dt_bias"]).reshape(t, 16, 128)
    d = mx.exp(-5 * mx.sigmoid(mx.exp(w[p + "A_log"].astype(P))[:, None] * d))
    b = mx.sigmoid(lin(w, x, p + "b_proj").astype(P))
    y, s = scan(
        inputs=[q, k, v, d, b, state],
        template=[("T", t)],
        grid=(16 * 128 * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[q.shape, state.shape],
        output_dtypes=[P, P],
    )
    y = norm(w, y.astype(F), p + "o_norm").reshape(t, -1) * mx.sigmoid(packed[:, 4])
    return lin(w, y, p + "o_proj"), (s, hist[:, -3:])


def rot(x, c, s):
    a = x[..., ::2].astype(P)
    b = x[..., 1::2].astype(P)
    return mx.concatenate([a * c - b * s, b * c + a * s], -1).astype(F)


def mla(w, x, p, past, offset, c, s, mask):
    t = x.shape[0]
    q = lin(
        w, norm(w, lin(w, x, p + "q_a_proj"), p + "q_a_layernorm"), p + "q_b_proj"
    ).reshape(t, 16, 192)
    z = lin(w, x, p + "kv_a_proj_with_mqa")
    kv = lin(w, norm(w, z[:, :512], p + "kv_a_layernorm"), p + "kv_b_proj").reshape(
        t, 16, 256
    )
    q = mx.concatenate([q[:, :, :128], rot(q[:, :, 128:], c, s)], -1).swapaxes(0, 1)
    kr = mx.broadcast_to(rot(z[:, None, 512:], c, s), (t, 16, 64))
    k = mx.concatenate([kv[:, :, :128], kr], -1)
    k, v = [
        mx.slice_update(old, u.swapaxes(0, 1), offset, axes=[1])
        for old, u in zip(past, (k, kv[:, :, 128:]))
    ]
    prob = mx.softmax(
        (q @ k.swapaxes(1, 2)).astype(P) * (192**-0.5) + mask, axis=-1
    ).astype(F)
    out = (prob @ v).swapaxes(0, 1) * mx.sigmoid(lin(w, x, p + "g_proj"))[:, :, None]
    return lin(w, out.reshape(t, -1), p + "dense"), (k, v)


def shared(w, x, p):
    g, u = mx.split(lin(w, x, p + "gu"), 2, axis=-1)
    return lin(w, g * mx.sigmoid(g) * u, p + "down_proj")


def moe(w, x, p):
    scores = mx.sigmoid(x.astype(P) @ w[p + "gate.weight"].astype(P).T)
    idx, a = route(scores, w[p + "gate.expert_bias"])
    y = project(w, p, x, idx)
    return shared(w, x, p + "shared_experts.") + (y * a[:, :, None]).sum(1).astype(F)


def initial(capacity):
    return [
        (mx.zeros((16, 128, 128), P), mx.zeros((3, 3, 2048), F))
        if i % 4 != 3
        else (mx.zeros((16, capacity, 192), F), mx.zeros((16, capacity, 128), F))
        for i in range(24)
    ]


def embed(w, ids):
    return mx.dequantize(
        *(mx.array(w["word_embeddings.weight." + k][ids]) for k in "qsb"),
        group_size=64,
        bits=8,
    )


def step(w, x, offset, past):
    pos = offset + mx.arange(x.shape[0])
    phase = pos[:, None, None] * mx.exp(mx.arange(32) * (-np.log(6000000.0) / 32))
    c = mx.cos(phase)
    s = mx.sin(phase)
    mask = mx.where(pos[:, None] >= mx.arange(past[3][0].shape[1]), 0.0, -1e9)
    nxt = []
    for i in range(24):
        p = f"layers.{i}."
        r = norm(w, x, p + "input_layernorm")
        a = p + "attention."
        y, kv = (
            mla(w, r, a, past[i], offset, c, s, mask)
            if i % 4 == 3
            else kda(w, r, a, past[i])
        )
        nxt.append(kv)
        x = x + y
        x = x + (moe if i else shared)(
            w, norm(w, x, p + "post_attention_layernorm"), p + "mlp."
        )
    logits = lin(w, norm(w, x[-1:], "norm"), "lm_head")[0, :157215]
    return mx.where(mx.arange(157215) == 156894, -mx.inf, logits), nxt


class Think:
    def __init__(self, root, cache, context=2048):
        self.capacity = context
        self.spec = json.loads((root / "config.json").read_text())["duplex"]
        protocol = self.spec["protocol"]
        if (protocol["chunk_ms"], protocol["max_text_tokens"],
                protocol["prepared_model_vocab_rows"]) != (400, 5, 157248):
            raise ValueError("This MLX implementation expects the Live 400 ms, five-token protocol")
        self.proto = DuplexProtocol(Tok(root), protocol)
        self.w = w = load(cache)
        self.cnn = mx.compile(lambda x: cnn(w, x))
        self.sil = self.cnn(spec(np.zeros(6400, "f")))
        mx.eval(self.sil)
        self.win = {
            n: mx.compile(lambda h, b, n=n: window(w, h, b, n)) for n in (15, 30, 45)
        }
        self.zero_window = None
        self.embeds = {}
        for first in (True, False):
            ids, off = self.proto.chunk_ids(first)
            if not first:
                ids.insert(0, self.proto.im_end)
                off += 1
            values = embed(w, ids)
            self.embeds[first] = (values[:off], values[off + 5 :])
        mx.eval(self.embeds)
        self.f = mx.compile(lambda x, o, state: step(w, x, o, state))
        self.prefix = None

    def encode_block(self, pcm):
        # Within one Left8 window every chunk restarts its own position indices.
        # Repeated zero blocks have identical Q/K/V. One key with log(n) bias
        # implements n identical keys in each bidirectional attention layer.
        silent = not np.any(pcm)
        current = self.sil if silent else self.cnn(spec(pcm))
        self.history = (self.history + [current])[-9:]
        zeros = sum(z is self.sil for z in self.history)
        if zeros == 9 and self.zero_window is not None:
            return self.zero_window
        last = max((j for j, x in enumerate(self.history) if x is self.sil), default=-1)
        blocks = [
            h for j, h in enumerate(self.history) if h is not self.sil or j == last
        ]
        length = ((len(blocks) + 2) // 3) * 15
        skip = length - len(blocks) * 5
        bias = np.full((1, length), -1e4, dtype="f2")
        bias[:, skip:] = 0
        if zeros > 1:
            j = skip + next(i for i, b in enumerate(blocks) if b is self.sil) * 5
            bias[:, j : j + 5] = np.log(zeros)
        if skip:
            blocks.insert(0, mx.zeros((skip, 1280), F))
        value = self.win[length](mx.concatenate(blocks, axis=0), mx.array(bias))
        if zeros == 9:
            self.zero_window = value
        return value

    def feed(self, x):
        if self.offset + x.shape[0] > self.capacity:
            raise ValueError("cache full")
        out, self.cache = self.f(x, mx.array([self.offset]), self.cache)
        self.offset += x.shape[0]
        sel = mx.argmax(out)
        mx.eval(out, self.cache, sel)
        return int(sel.item())

    def start(self, system=None):
        system = self.proto.system_ids(session_prompt(system, self.spec["system_prompt"])["text"])
        if self.prefix is None or list(system) != self.prefix[0]:
            self.offset = 0
            self.cache = initial(self.capacity)
            for j in range(0, len(system), 32):
                self.feed(embed(self.w, list(system[j : j + 32])))
            self.prefix = list(system), self.offset, self.cache
        _, self.offset, self.cache = self.prefix
        self.history = []
        self.proto.reset()
        self.i = 0

    def chunk(self, pcm):
        if pcm.shape != (6400,) or not np.isfinite(pcm).all():
            raise ValueError("Expected a finite mono 400 ms block at 16 kHz")
        i = self.i
        t = now()
        z = self.encode_block(pcm)
        mx.eval(z, self.history)
        ta = now()
        pre, post = self.embeds[i == 0]
        x = mx.concatenate([pre, z, post], 0)
        tokens = []
        for j in range(MAX_DUPLEX_TOKENS):
            token = self.feed(x)
            if not j:
                tp = now()
            tokens.append(token)
            if token == self.proto.im_end:
                break
            x = embed(self.w, [token])
        # Commit the delimiter with the next prefill. Never inject a synthetic
        # delimiter into a truncated response.
        if tokens[-1] != self.proto.im_end:
            raise RuntimeError(f"Missing chunk boundary after {MAX_DUPLEX_TOKENS} tokens")
        event = self.proto.parse(tokens)
        self.i += 1
        end = now()
        event.update(
            seq=i,
            cache_tokens=self.offset + 1,
            audio_ms=round(1000 * (ta - t), 2),
            prefill_ms=round(1000 * (tp - ta), 2),
            decode_ms=round(1000 * (end - tp), 2),
            step_ms=round(1000 * (end - t), 2),
        )
        return event

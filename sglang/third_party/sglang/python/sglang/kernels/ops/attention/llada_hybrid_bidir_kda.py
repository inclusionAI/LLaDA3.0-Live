"""Read-only bidirectional KDA for the llada-hybrid noisy block.

Each program owns a direction and a tile of value channels. The clean prefix
initializes the forward lane only. The reverse lane reads strictly later slots.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _torch_sigmoid(x):
    # Match the FP32 exp and round-to-nearest division in the eager CUDA path.
    return tl.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit
def _pack_bidir_inputs(
    Q,
    K,
    V,
    A,
    BETA,
    A_LOG,
    DT,
    CQ,
    CK,
    CV,
    G,
    WRITE,
    T: tl.constexpr,
    H: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    AS: tl.constexpr,
    BS: tl.constexpr,
    DS: tl.constexpr,
    LS: tl.constexpr,
    RAW_BETA: tl.constexpr,
    LOWER: tl.constexpr,
):
    row = tl.program_id(0)
    batch, pos, head = row // (T * H), row // H % T, row % H
    key = tl.arange(0, BK)
    val = tl.arange(0, BV)
    q = tl.load(
        Q + batch * QS[0] + pos * QS[1] + head * QS[2] + key * QS[3], key < DK, other=0
    )
    k = tl.load(
        K + batch * KS[0] + pos * KS[1] + head * KS[2] + key * KS[3], key < DK, other=0
    )
    v = tl.load(
        V + batch * VS[0] + pos * VS[1] + head * VS[2] + val * VS[3], val < DV, other=0
    )
    tl.store(CQ + row * DK + key, q, key < DK)
    tl.store(CK + row * DK + key, k, key < DK)
    tl.store(CV + row * DV + val, v, val < DV)
    raw = tl.load(
        A + batch * AS[0] + pos * AS[1] + head * AS[2] + key * AS[3], key < DK, other=0
    ).to(tl.float32)
    bias = tl.load(DT + head * DS[0] + key * DS[1], key < DK, other=0).to(tl.float32)
    rate = libdevice.exp(tl.load(A_LOG + head * LS).to(tl.float32))
    x = raw + bias
    if LOWER is None:
        g = -rate * tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
    else:
        g = LOWER * _torch_sigmoid(rate * x)
    beta = tl.load(BETA + batch * BS[0] + pos * BS[1] + head * BS[2]).to(tl.float32)
    if RAW_BETA:
        beta = _torch_sigmoid(beta)
    tl.store(G + row * DK + key, g, key < DK)
    tl.store(WRITE + row, beta)


@triton.jit
def _bidir_scan(
    Q,
    K,
    V,
    G,
    BETA,
    STATE,
    OUT,
    B: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
):
    value_col = tl.program_id(0) * BV + tl.arange(0, BV)
    bh = tl.program_id(1)
    reverse = tl.program_id(2)
    key_col = tl.arange(0, BK)
    if reverse == 0:
        state = tl.load(
            STATE + (bh * DK + key_col[:, None]) * DV + value_col[None, :],
            (key_col[:, None] < DK) & (value_col[None, :] < DV),
            other=0,
        ).to(tl.float32)
    else:
        state = tl.full((BK, BV), 0, tl.float32)
    for step in range(T):
        pos = tl.where(reverse == 0, step, T - 1 - step)
        row = ((bh // H) * T + pos) * H + bh % H
        q = tl.load(Q + row * DK + key_col, key_col < DK, other=0).to(tl.float32)
        k = tl.load(K + row * DK + key_col, key_col < DK, other=0).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * SCALE
        k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
        read = tl.full((BV,), 0, tl.float32)
        if reverse != 0:
            read = tl.sum(q[:, None] * state, axis=0)
        gate = tl.load(G + row * DK + key_col, key_col < DK, other=0).to(tl.float32)
        state = state * tl.exp(gate)[:, None]
        beta = tl.load(BETA + row).to(tl.float32)
        value = tl.load(V + row * DV + value_col, value_col < DV, other=0).to(
            tl.float32
        )
        residual = value - tl.sum(k[:, None] * state, axis=0)
        state = state + (beta * k)[:, None] * residual[None, :]
        if reverse == 0:
            read = tl.sum(q[:, None] * state, axis=0)
        tl.store(
            OUT + (reverse * B * T * H + row) * DV + value_col, read, value_col < DV
        )


def _prepare_inputs(q, k, v, a, b, A_log, dt_bias, lower_bound):
    batch, width, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    raw_beta = a.ndim == 3
    a = a.reshape_as(q)
    b = b.reshape(batch, width, heads)
    dt_bias = dt_bias.reshape(heads, key_dim)
    A_log = A_log.reshape(heads)
    cq, ck, cv = (
        torch.empty_like(t, memory_format=torch.contiguous_format) for t in (q, k, v)
    )
    g = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    write = torch.empty(b.shape, dtype=torch.float32, device=q.device)
    _pack_bidir_inputs[(batch * width * heads,)](
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        cq,
        ck,
        cv,
        g,
        write,
        width,
        heads,
        key_dim,
        value_dim,
        triton.next_power_of_2(key_dim),
        triton.next_power_of_2(value_dim),
        q.stride(),
        k.stride(),
        v.stride(),
        a.stride(),
        b.stride(),
        dt_bias.stride(),
        A_log.stride(0),
        raw_beta,
        lower_bound,
        enable_fp_fusion=False,
    )
    return cq, ck, cv, g, write


def llada_hybrid_bidir_kda_preview(
    q, k, v, a, b, state_vk, slots, A_log, dt_bias, lower_bound
):
    """Q/K/V [B,T,H,D]. SGLang stores persistent state as [slot,H,V,K].

    A flat gate projection carries raw beta logits. The unfused projection
    passes a four-dimensional gate and already activated beta.
    """
    batch, width, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    cq, ck, cv, g, write = _prepare_inputs(q, k, v, a, b, A_log, dt_bias, lower_bound)
    initial = state_vk.transpose(-1, -2).index_select(0, slots)
    output = torch.empty(
        (2, batch, width, heads, value_dim), dtype=torch.float32, device=v.device
    )
    _bidir_scan[(triton.cdiv(value_dim, 16), batch * heads, 2)](
        cq,
        ck,
        cv,
        g,
        write,
        initial,
        output,
        batch,
        width,
        heads,
        key_dim,
        value_dim,
        triton.next_power_of_2(key_dim),
        16,
        key_dim**-0.5,
        num_warps=4,
    )
    out = torch.empty_like(cv)
    return torch.add(output[0], output[1], out=out)

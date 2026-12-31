"""Decode GGML blocks inside the CUDA dot product, with FP32 accumulation."""
import torch
import triton
import triton.language as tl


@triton.jit
def _linear(X, W, Scales, Y, K: tl.constexpr, N: tl.constexpr,
            BYTES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    batch = tl.program_id(1)
    i = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0., tl.float32)
    for start in range(0, K, BLOCK):
        k = start + i
        off = (row * (K // 32) + k // 32) * BYTES
        scale = tl.load(Scales + off // 2).to(tl.float32)
        if BYTES == 34:
            q = tl.load(W + off + 2 + k % 32).to(tl.int8, bitcast=True).to(tl.int32)
        else:
            lo = tl.load(W + off + (BYTES - 16) + k % 16).to(tl.int32)
            q = (lo >> ((k // 16 % 2) * 4)) & 15
            if BYTES == 22:
                hi = tl.load(W + off + 2 + (k % 32) // 8).to(tl.int32)
                q = q + (((hi >> (k % 8)) & 1) * 16) - 16
            else:
                q = q - 8
        acc += tl.load(X + batch * K + k) * (q.to(tl.float32) * scale)
    tl.store(Y + batch * N + row, tl.sum(acc, axis=0))


def linear(x, w, block_bytes):
    k, n = x.shape[-1], w.shape[0]
    if k % 1024 or block_bytes not in (18, 22, 34):
        raise ValueError("Unsupported Talker projection")
    result = torch.empty((*x.shape[:-1], n), device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _linear[(n, x.numel() // k)](x, w, w.view(torch.float16), result,
                                     k, n, block_bytes, 1024, num_warps=4)
    return result

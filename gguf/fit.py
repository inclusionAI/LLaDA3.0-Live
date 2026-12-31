"""Fit GGML block scales with activation-weighted squared error."""
import gguf
import numpy as np
import torch


@torch.inference_mode()
def fit_rows(rows, kind, importance):
    """Encode 32-element blocks. Keep the reference codebook as a candidate."""
    bits = {gguf.GGMLQuantizationType.Q8_0: 8, gguf.GGMLQuantizationType.Q5_0: 5,
            gguf.GGMLQuantizationType.Q4_0: 4}[kind]
    x = rows.float().reshape(len(rows), -1, 32)
    w = importance.reshape(1, -1, 32).float()
    if x.shape[1] != w.shape[1]:
        raise ValueError("Mismatched importance width")
    hi = 2 ** (bits - 1) - 1
    if bits == 8:
        scale = x.abs().amax(-1, keepdim=True) / hi
        lo = -hi
    else:
        lo = -hi - 1
        scale = x.gather(-1, x.abs().argmax(-1, keepdim=True)) / lo
    ratio = x / torch.where(scale == 0, 1, scale)
    q = (ratio.sign() * (ratio.abs() + 0.5).floor() if bits == 8
         else (ratio + 0.5).floor()).clamp(lo, hi)
    d = scale.half().float()
    loss = (w * (x - q * d).square()).sum(-1, keepdim=True)
    for factor in (1., .98, .94, .88, 1.04):
        trial = (ratio / factor).round().clamp(lo, hi)
        numerator = (w * trial * x).sum(-1, keepdim=True)
        denom = (w * trial.square()).sum(-1, keepdim=True)
        step = (numerator / denom.clamp_min(1e-20)).half().float()
        err = (w * (x - step * trial).square()).sum(-1, keepdim=True)
        better = err < loss
        q = torch.where(better, trial, q)
        d = torch.where(better, step, d)
        loss = torch.minimum(loss, err)
    items = [d.half().contiguous().view(torch.uint8)]
    if bits == 8:
        items.append(q.to(torch.int8).view(torch.uint8))
    else:
        codes = (q - lo).byte()
        if bits == 5:
            shifts = torch.arange(8, device=x.device, dtype=torch.uint8)
            high = (codes >> 4).unflatten(-1, (4, 8))
            items.append((high << shifts).sum(-1).byte())
        items.append((codes[..., :16] & 15) | (codes[..., 16:] << 4))
    return torch.cat(items, -1).reshape(len(rows), -1).cpu().numpy()


def fit_matrix(source, target, kind, importance):
    """Fit a dense matrix or a stack of expert/head matrices in bounded memory."""
    if not np.isfinite(importance).all() or np.any(importance <= 0):
        raise ValueError("Expected positive finite calibration data")
    groups = int(np.prod(source.shape[:-2]))
    n, k = source.shape[-2:]
    if importance.shape != (groups, k):
        raise ValueError(f"Expected importance shape {(groups, k)}, got {importance.shape}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    matrices = source.reshape(groups, n, k)
    out = target.reshape(groups, n, -1)
    weights = torch.from_numpy(importance).to(device)
    for group in range(groups):
        for start in range(0, n, 2048):
            block = matrices[group, start:start + 2048].to(device)
            out[group, start:start + len(block)] = fit_rows(block, kind, weights[group])


def refit_q8(source, target, importance):
    # llama.cpp's Q8_0 encoder ignores importance weights. Refit selected matrices
    # before the temporary quantized file is published.
    original = gguf.GGUFReader(source, mode="c")
    result = gguf.GGUFReader(target, mode="r+")
    refs = {t.name: t for t in original.tensors}
    count = 0
    for t in result.tensors:
        if t.name not in importance or t.tensor_type != gguf.GGMLQuantizationType.Q8_0:
            continue
        ref = refs[t.name]
        if ref.tensor_type != gguf.GGMLQuantizationType.BF16:
            continue
        x = torch.from_numpy(ref.data.view(np.uint16)).view(torch.bfloat16)
        fit_matrix(x, t.data, t.tensor_type, importance[t.name])
        count += 1
    if not count:
        raise ValueError("No matching Q8_0 weights")
    result.data.flush()
    print("Refitted Q8_0 tensors", count, flush=True)

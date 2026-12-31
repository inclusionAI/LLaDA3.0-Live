"""Repack only the temporal predictor in an existing Q4_0 Talker."""
import argparse
import json
from pathlib import Path

import gguf
import numpy as np
import torch

from components import MIXED, Q, TALKER, Weights, pack


def priorities(data, stats):
    """Estimate relative Q4 reconstruction error on sampled rows per projection."""
    matrices = {}
    for key in data.keys():
        if not key.startswith("mtp.") or ".embedding." in key or not key.endswith(".weight"):
            continue
        a = data.get_tensor(key)
        if a.ndim != 2:
            continue
        w = stats[key]
        if (w.shape != (1, a.shape[-1]) or not np.isfinite(w).all()
                or w.min() < 0):
            raise ValueError(f"Invalid input moments for {key}")
        if not w.any():
            w = np.ones_like(w)
        x = a[::8].float().numpy()
        y = gguf.dequantize(gguf.quantize(x, Q.Q4_0), Q.Q4_0)
        error = ((x - y) ** 2 * w).sum() / max((x * x * w).sum(), 1e-12)
        matrices[key] = (float(error), a.numel())
    return matrices


def allocate(scores, share):
    if not 0 <= share <= 1:
        raise ValueError("Expected a Q8 parameter fraction in [0, 1]")
    left = int(sum(size for _, size in scores.values()) * share)
    plan = {}
    for key in sorted(scores, key=lambda k: (-scores[k][0], k)):
        size = scores[key][1]
        plan[key] = Q.Q4_0
        if size <= left:
            plan[key] = Q.Q8_0
            left -= size
    return plan


def convert(src, output, stats, share):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    tmp = output.with_suffix(".partial")
    with Weights(src) as data:
        if data.profile != "Q4_0":
            raise ValueError("Use the released Q4_0 Talker as the source")
        plan = allocate(priorities(data, stats), share)
        if len(plan) != 131:
            raise ValueError("Expected the 19-layer Live temporal predictor")
        writer = gguf.GGUFWriter(tmp, TALKER)
        writer.add_string("llada_live.talker_profile", MIXED)
        writer.add_string("llada_live.keys", json.dumps({t.name:k for k,t in data.tensors.items()}))
        for k, t in data.tensors.items():
            kind = plan.get(k, t.tensor_type)
            values = t.data
            if k in plan:
                w = stats[k].astype(np.float32)
                importance = .98 * w / w.mean() + .02 if w.any() else np.ones_like(w)
                values = pack(data.get_tensor(k), kind, importance)
            writer.add_tensor(t.name, values, raw_dtype=kind)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        with Weights(tmp) as result:
            if result.keys() != data.keys():
                raise ValueError("Incomplete GGUF")
            for k,t in data.tensors.items():
                got = result.tensors[k]
                if k not in plan:
                    if t.tensor_type != got.tensor_type or not np.array_equal(t.data, got.data):
                        raise ValueError(f"Unexpected change to {k}")
                    continue
                if got.tensor_type != plan[k]:
                    raise ValueError(f"Unexpected quantization for {k}")
                decoded = gguf.dequantize(got.data[::16], got.tensor_type)
                target = data.get_tensor(k)[::16].float().numpy()
                error = np.linalg.norm(decoded-target) / max(np.linalg.norm(target), 1e-12)
                if not np.isfinite(error) or error > .25:
                    raise ValueError(f"Invalid reconstruction for {k}")
    tmp.replace(output)
    print(output, output.stat().st_size, "bytes;", list(plan.values()).count(Q.Q8_0), "Q8 projections")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--imatrix", type=Path, required=True)
    p.add_argument("--q8-share", type=float, default=.38)
    p.add_argument("--out-dir", type=Path)
    args = p.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    folder = args.model_root / "talker"
    with np.load(args.imatrix, allow_pickle=False) as data:
        convert(folder / "talker-Q4_0.gguf", (args.out_dir or folder) / f"talker-{MIXED}.gguf",
                dict(data), args.q8_share)

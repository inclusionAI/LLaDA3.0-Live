"""Prepare an MLX affine cache from a Live GGUF snapshot, without Metal or PyTorch."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import gguf
import numpy as np


def affine(x, bits):
    """Pack consecutive values, low bits first, with one affine map per 64 columns."""
    if bits not in (4, 8) or x.shape[-1] % 64:
        raise ValueError("Expected 4 or 8 bits and complete groups of 64")
    rows = x.astype(np.float32, copy=False).reshape(*x.shape[:-1], -1, 64)
    bias = rows.min(-1)
    scale = np.maximum((rows.max(-1) - bias) / (2**bits - 1), 1e-7)
    q = np.rint((rows - bias[..., None]) / scale[..., None]).clip(0, 2**bits - 1)
    q = q.reshape(x.shape).astype(np.uint8)
    if bits == 4:
        q = q[..., ::2] | (q[..., 1::2] << 4)
    return q, scale.astype(np.float16), bias.astype(np.float16)


def store(dst, name, arrays):
    for suffix, value in arrays.items():
        if value.dtype != np.uint8 and not np.isfinite(value).all():
            raise ValueError(f"Non-finite values in {name}{suffix}")
        with dst.open(name + suffix + ".npy", "w", force_zip64=True) as f:
            np.lib.format.write_array(f, np.ascontiguousarray(value), allow_pickle=False)


def project(dst, name, x):
    if x.ndim == 2 and x.shape[1] % 64 == 0 and x.shape[0] >= 256 and "gate.weight" not in name:
        store(dst, name, dict(zip((".q", ".s", ".b"), affine(x, 8))))
    else:
        store(dst, name, {"": x.astype(np.float16)})


def unpack(t, section=slice(None)):
    # llama.cpp may serialize the language weights as four-dimensional
    # tensors after quantization. Remove padding before slicing expert banks.
    data = t.data
    while data.ndim > 1 and data.shape[0] == 1:
        data = data[0]
    return gguf.dequantize(data[section], t.tensor_type)


def experts(dst, name, sources):
    # Do not expand the whole bank into float32 at once.
    chunks = [[], [], []]
    for start in range(0, 128, 4):
        rows = np.concatenate([unpack(t, slice(start, start+4)) for t in sources], axis=1)
        for parts, a in zip(chunks, affine(rows, 4)):
            parts.append(a)
    store(dst, name, {k: np.concatenate(v) for k, v in zip((".q", ".s", ".b"), chunks)})


def convert(root, dst, profile):
    reader = gguf.GGUFReader(root / f"LLaDA3.0-Live-Thinker-{profile}.gguf")
    audio = gguf.GGUFReader(root / "thinker/audio.gguf")
    if (reader.get_field("general.architecture").contents() != "bailingmoe3"
            or audio.get_field("general.architecture").contents() != "llada3_live_audio"):
        raise ValueError("Use the released Live Thinker and its audio tower")
    names = json.loads(audio.get_field("llada_live.keys").contents())
    for t in audio.tensors:
        project(dst, names[t.name], gguf.dequantize(t.data, t.tensor_type))
    tensors = {t.name: t for t in reader.tensors}
    if tuple(tensors["token_embd.weight"].shape[:2]) != (1536, 157248):
        raise ValueError(f"Unexpected Live vocabulary {tensors['token_embd.weight'].shape}")
    for src, key in [("token_embd", "word_embeddings"), ("output_norm", "norm"), ("output", "lm_head")]:
        project(dst, key + ".weight", unpack(tensors.pop(src + ".weight")))
    for i in range(24):
        p = f"layers.{i}."
        b = f"blk.{i}."

        def take(name):
            return unpack(tensors.pop(b + name))

        mapping = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm"}
        for op in ("gate", "up", "down"):
            if i:
                mapping[f"ffn_{op}_shexp"] = f"mlp.shared_experts.{op}_proj"
            else:
                mapping[f"ffn_{op}"] = f"mlp.{op}_proj"
        if i:
            mapping["ffn_gate_inp"] = "mlp.gate"
            project(dst, p + "mlp.gate.expert_bias", take("exp_probs_b.bias"))
            for key, ops in (("gu", ("gate", "up")), ("down", ("down",))):
                experts(dst, p + "mlp.experts." + key,
                        [tensors.pop(b + f"ffn_{op}_exps.weight") for op in ops])
        if i % 4 == 3:
            attn = dict(attn_output="dense", attn_gate="g_proj", attn_kv_a_mqa="kv_a_proj_with_mqa",
                        attn_kv_a_norm="kv_a_layernorm", attn_q_a="q_a_proj", attn_q_b="q_b_proj",
                        attn_q_a_norm="q_a_layernorm")
            kv = np.concatenate([take("attn_k_b.weight").swapaxes(1, 2), take("attn_v_b.weight")], axis=1)
            project(dst, p + "attention.kv_b_proj.weight", kv.reshape(4096, 512))
        else:
            attn = dict(attn_output="o_proj", ssm_beta="b_proj", ssm_f_a="f_proj",
                        ssm_g_a="g_proj", ssm_norm="o_norm")
            for c in "qkv":
                attn["attn_" + c] = c + "_proj"
                project(dst, p + f"attention.{c}_conv1d.weight",
                        take(f"ssm_conv1d_{c}.weight").reshape(2048, 1, 4))
            project(dst, p + "attention.dt_bias", take("ssm_dt.bias"))
            project(dst, p + "attention.A_log", np.log(take("ssm_a").reshape(16)))
        mapping.update({k: "attention." + v for k, v in attn.items()})
        for src, key in mapping.items():
            project(dst, p + key + ".weight", take(src + ".weight"))
    if tensors:
        raise ValueError(f"Unexpected Thinker tensors {list(tensors)[:5]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--profile", default="BF16", choices=["BF16", "Q8_0", "Q6_K", "Q5_K_M",
                                                             "Q5_K_S", "Q4_K_M", "Q4_K_S", "Q3_K_M"])
    args = parser.parse_args()
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    if args.cache.suffix != ".npz" or args.cache.exists():
        parser.error("Choose an unused .npz cache path")
    with TemporaryDirectory(dir=args.cache.parent) as tmp:
        partial = Path(tmp) / "cache.npz"
        with ZipFile(partial, "w") as writer:
            convert(args.model_root, writer, args.profile)
        partial.replace(args.cache)

"""GGUF sidecars read by the Live PyTorch audio and speech graphs."""
import json
from pathlib import Path
import shutil

import gguf
import numpy as np
import torch
from safetensors import safe_open

AUDIO = "llada3_live_audio"
TALKER = "llada3_live_talker"


Q = gguf.GGMLQuantizationType
TALKER_TYPES = {q.name: q for q in (Q.Q8_0, Q.Q5_0, Q.Q4_0)}
MIXED = "Q4_0_MTP"
TEXT = "talker.model.text_embedding.weight"


def quant_type(key, profile):
    if profile == "original":
        return None
    if key == TEXT:
        return Q.Q8_0
    if key.startswith("talker.model.layers.") and key.endswith("_proj.weight"):
        return Q.Q4_0 if profile == MIXED else TALKER_TYPES[profile]
    return None


def pack(tensor, kind, importance=None):
    # Bound temporary FP32 allocations even for the 152k-row text table.
    if tensor.ndim != 2 or tensor.shape[1] % 32:
        raise ValueError("Expected a matrix with complete 32-element blocks")
    shape = gguf.quant_shape_to_byte_shape(tuple(tensor.shape), kind)
    out = np.empty(shape, dtype=np.uint8)
    if importance is not None:
        from fit import fit_matrix
        fit_matrix(tensor, out, kind, importance)
        return out
    for i in range(0, len(tensor), 1024):
        rows = tensor[i:i + 1024].float().numpy()
        out[i:i + len(rows)] = gguf.quantize(rows, kind)
    return out


def export_component(root, output, arch, profile="original", importance=None):
    output.parent.mkdir(exist_ok=True, parents=True)
    temp = output.with_suffix(".partial")
    writer = gguf.GGUFWriter(temp, arch)
    names = {}
    if profile != "original":
        if profile not in TALKER_TYPES or arch != TALKER:
            raise ValueError("Unsupported speech profile")
        writer.add_string("llada_live.talker_profile", profile)
    with safe_open(root / "model.safetensors", framework="pt") as src:
        for key in src.keys():
            if arch == AUDIO and key.startswith("thinker.language_model."):
                continue
            name = key.removeprefix("thinker.")
            # GGML limits tensor names to 63 bytes. Keep the original lookup key.
            short = name if len(name.encode()) < 64 else f"live.tensor.{len(names)}"
            names[short] = name
            t = src.get_tensor(key)
            kind = quant_type(key, profile)
            if kind is not None:
                weights = importance[key] if importance is not None and key != TEXT else None
                writer.add_tensor(short, pack(t, kind, weights), raw_dtype=kind)
            elif t.dtype == torch.bfloat16:
                data = t.view(torch.uint8).numpy()
                writer.add_tensor(short, data, raw_dtype=gguf.GGMLQuantizationType.BF16)
            elif t.dtype == torch.float32:
                writer.add_tensor(short, t.numpy())
            else:
                raise ValueError(f"Unsupported {name} {t.dtype}")
        writer.add_string("llada_live.keys", json.dumps(names))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    temp.replace(output)


class Weights:
    def __init__(self, path, *, framework="pt", arch=TALKER):
        reader = gguf.GGUFReader(path, mode="c")
        if reader.get_field("general.architecture").contents() != arch:
            raise ValueError(f"Expected {arch}")
        field = reader.get_field("llada_live.talker_profile")
        self.profile = field.contents() if field else "original"
        if self.profile != "original" and (self.profile not in (*TALKER_TYPES, MIXED) or arch != TALKER):
            raise ValueError("Invalid Talker profile")
        names = json.loads(reader.get_field("llada_live.keys").contents())
        self.tensors = {names[t.name]: t for t in reader.tensors}
        if len(self.tensors) != len(names) or len(names) != len(reader.tensors):
            raise ValueError("Missing or duplicate sidecar tensors")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.tensors.clear()

    def keys(self):
        return self.tensors.keys()

    def get_tensor(self, key):
        t = self.tensors[key]
        shape = tuple(int(x) for x in t.shape[::-1])
        kind = quant_type(key, self.profile)
        if (self.profile == MIXED and key.startswith("mtp.") and key.endswith(".weight")
                and ".embedding." not in key and t.data.ndim == 2):
            if t.tensor_type not in (Q.Q4_0, Q.Q8_0):
                raise ValueError(f"Unexpected temporal projection for {key}")
            kind = t.tensor_type
        if kind is not None:
            if t.tensor_type != kind:
                raise ValueError(f"Unexpected quantization for {key}")
            return torch.from_numpy(t.data)
        if t.tensor_type == gguf.GGMLQuantizationType.BF16:
            return torch.from_numpy(t.data.view(np.uint16)).view(torch.bfloat16).reshape(shape)
        if t.tensor_type == gguf.GGMLQuantizationType.F32:
            return torch.from_numpy(t.data).reshape(shape)
        raise ValueError(f"Unexpected sidecar type {t.tensor_type}")


def copy_assets(src, dst):
    config = json.loads((src / "config.json").read_text())
    # The GGUF repository ships data alone. Load local model classes explicitly.
    config.pop("auto_map", None)
    (dst / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "added_tokens.json", "chat_template.jinja"):
        if (src / name).exists():
            shutil.copyfile(src / name, dst / name)


def export(root, dest):
    for part, arch, filename in (
        ("thinker", AUDIO, "audio.gguf"), ("talker", TALKER, "talker.gguf")
    ):
        src, dst = root / part, dest / part
        export_component(src, dst / filename, arch)
        copy_assets(src, dst)
        with safe_open(src / "model.safetensors", framework="pt") as ref, Weights(
            dst / filename, arch=arch
        ) as w:
            prefix = "thinker." if part == "thinker" else ""
            for key in w.keys():
                if not torch.equal(w.get_tensor(key), ref.get_tensor(prefix + key)):
                    raise ValueError(f"Mismatch at {key}")
            print(part, len(w.keys()), "exact tensor matches", flush=True)


def export_talker(root, dest, profile, importance=None):
    src = root / "talker"
    dst = dest / "talker"
    path = dst / f"talker-{profile}.gguf"
    export_component(src, path, TALKER, profile, importance)
    copy_assets(src, dst)
    with safe_open(src / "model.safetensors", framework="pt") as ref, Weights(path) as data:
        if set(data.keys()) != set(ref.keys()) or data.profile != profile:
            raise ValueError("Invalid Talker export")
        count = 0
        for key in data.keys():
            weight, expected = data.get_tensor(key), ref.get_tensor(key)
            kind = quant_type(key, profile)
            if kind is None:
                if not torch.equal(weight, expected):
                    raise ValueError(f"Changed unquantized tensor {key}")
                continue
            count += 1
            # Decode a spread of rows with the reference GGUF reader.
            sample = slice(None, None, max(1, len(weight) // 32))
            decoded = gguf.dequantize(weight[sample].numpy(), kind)
            target = expected[sample].float().numpy()
            error = np.linalg.norm(decoded - target) / max(np.linalg.norm(target), 1e-8)
            if not np.isfinite(error) or error > 0.2:
                raise ValueError(f"Invalid reconstruction for {key}: {error}")
        if count != 197:
            raise ValueError(f"Expected 196 projections and one text embedding, got {count}")
        print(profile, path.stat().st_size, count, "quantized tensors", flush=True)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--talker-only", nargs="+", choices=TALKER_TYPES)
    p.add_argument("--imatrix", type=Path)
    a = p.parse_args()
    if a.imatrix and not a.talker_only:
        p.error("--imatrix requires --talker-only")
    importance = None
    if a.imatrix:
        with np.load(a.imatrix, allow_pickle=False) as f:
            importance = dict(f)
    if a.talker_only:
        for profile in a.talker_only:
            export_talker(a.snapshot, a.dest, profile, importance)
    else:
        export(a.snapshot, a.dest)

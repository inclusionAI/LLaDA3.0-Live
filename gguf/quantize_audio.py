"""Pack the encoder transformer blocks from an existing Live audio sidecar."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import gguf

Q = gguf.GGMLQuantizationType
ARCH = "llada3_live_audio"
LINEAR = re.compile(r"audio_encoder\.layers\.(\d+)\.(fc[12]|self_attn\.(?:[qkv]|out)_proj)\.weight")


def convert(root):
    folder = root / "thinker"
    dst = folder / "audio-Q8_0.gguf"
    if dst.exists():
        raise FileExistsError(dst)
    reader = gguf.GGUFReader(folder / "audio.gguf")
    if reader.get_field("general.architecture").contents() != ARCH:
        raise ValueError("Expected a Live audio encoder")
    keys = reader.get_field("llada_live.keys").contents()
    names = json.loads(keys)
    counts = [0] * 32
    if len(set(names.values())) != len(reader.tensors):
        raise ValueError("Invalid audio tensor mapping")
    with TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / dst.name
        writer = gguf.GGUFWriter(path, ARCH)
        writer.add_string("llada_live.keys", keys)
        writer.add_string("llada_live.audio_profile", "Q8_0")
        for t in reader.tensors:
            data, kind = t.data, t.tensor_type
            if kind not in (Q.F32, Q.F16, Q.BF16):
                raise ValueError(f"Expected unquantized weights at {t.name}")
            match = LINEAR.fullmatch(names[t.name])
            if match:
                if len(t.shape) != 2 or t.shape[0] % 32:
                    raise ValueError(f"Invalid projection {t.name}")
                x = gguf.dequantize(data, kind).reshape(tuple(t.shape[::-1]))
                kind = Q.Q8_0
                data = gguf.quantize(x, kind)
                restored = gguf.dequantize(data, kind)
                if not np.isfinite(restored).all() or not np.isfinite(x).all():
                    raise ValueError(f"Nonfinite projection {t.name}")
                counts[int(match[1])] += 1
            writer.add_tensor(t.name, data, raw_dtype=kind)
        if counts != [6] * 32:
            raise ValueError(f"Unexpected encoder layout {counts}")
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        packed = gguf.GGUFReader(path)
        for a, b in zip(reader.tensors, packed.tensors, strict=True):
            if a.name != b.name or not np.array_equal(a.shape, b.shape):
                raise ValueError(f"Changed layout at {a.name}")
            if LINEAR.fullmatch(names[a.name]):
                if b.tensor_type != Q.Q8_0:
                    raise ValueError(a.name)
            elif a.tensor_type != b.tensor_type or not np.array_equal(a.data, b.data):
                raise ValueError(f"Changed unquantized tensor {a.name}")
        dst.hardlink_to(path)
    print(dst, dst.stat().st_size, "bytes,", sum(counts), "Q8_0 projections")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root", required=True, type=Path)
    convert(p.parse_args().model_root)

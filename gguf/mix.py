"""Assemble a mixed-precision Live Thinker from exports of one checkpoint."""
import argparse
from pathlib import Path
import tempfile

import gguf
import numpy as np

Q = gguf.GGMLQuantizationType


def read(path):
    r = gguf.GGUFReader(path)
    if (r.fields["general.architecture"].contents() != "bailingmoe3"
            or r.fields["llada_live.valid_vocab_size"].contents() != 157215):
        raise ValueError(f"Expected a Live Thinker at {path}")
    return r


def mix(source, dense, output, down=None, layers=()):
    if output.resolve() in {p.resolve() for p in (source, dense, down) if p}:
        raise ValueError("Use a separate output path")
    if bool(down) != bool(layers):
        raise ValueError("Supply both a down-projection donor and layer indices")
    base = read(source)
    shared = {t.name: t for t in read(dense).tensors}
    experts = {t.name: t for t in read(down).tensors} if down else {}
    seen = set()
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / output.name
        writer = gguf.GGUFWriter(path, "bailingmoe3")
        try:
            for f in base.fields.values():
                if f.name == "general.architecture" or f.name.startswith("GGUF."):
                    continue
                sub = f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None
                writer.add_key_value(f.name, f.contents(), f.types[0], sub_type=sub)
            for t in base.tensors:
                selected = t
                if t.name.startswith("blk.") and t.tensor_type != Q.F32:
                    layer = int(t.name.split(".")[1])
                    if "_exps." not in t.name:
                        selected = shared[t.name]
                    elif t.name.endswith(".ffn_down_exps.weight") and layer in layers:
                        selected = experts[t.name]
                        seen.add(layer)
                if not np.array_equal(t.shape, selected.shape) or selected.data.nbytes < t.data.nbytes:
                    raise ValueError(f"Invalid donor for {t.name}")
                writer.add_tensor(t.name, selected.data, raw_dtype=selected.tensor_type)
            if seen != set(layers):
                raise ValueError("Missing expert layers")
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        if len(read(path).tensors) != len(base.tensors):
            raise ValueError("Incomplete GGUF")
        path.replace(output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("dense", type=Path, help="Q8_0 export for attention and shared layers")
    ap.add_argument("output", type=Path)
    ap.add_argument("--down", type=Path, help="Higher precision export for selected expert projections")
    ap.add_argument("--layers", type=int, nargs="+", default=[])
    args = ap.parse_args()
    mix(args.source, args.dense, args.output, args.down, args.layers)

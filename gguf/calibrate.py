"""Collect squared input activations for Live GGUF quantization."""
import argparse
import ctypes as C
from pathlib import Path

import numpy as np
import torch

from reference import Thinker, audio_chunks, load_talker

Save = C.CFUNCTYPE(None, C.c_char_p, C.POINTER(C.c_double), C.POINTER(C.c_int64),
                  C.c_int, C.c_int)


def normalized(sums, counts):
    # Shrink rare experts toward their layer average and limit outlier influence.
    mean = sums.sum(0) / max(counts.sum(), 1)
    x = (sums + mean * 16) / (counts[:, None] + 16)
    x = x / np.maximum(x.mean(1, keepdims=True), 1e-20)
    return np.clip(x, 0.01, 100).astype(np.float32)


def collect(root, paths, tail):
    model = Thinker(root, "BF16")
    native = model.native
    native.stats = native.lib.live_new_stats()
    weights = {}
    coverage = []
    failures = []

    @Save
    def save(name, data, counts, experts, width):
        # ctypes cannot propagate a Python exception through the callback.
        try:
            sums = np.ctypeslib.as_array(data, shape=(experts, width))
            n = np.ctypeslib.as_array(counts, shape=(experts,))
            coverage.extend(n.tolist())
            weights[name.decode()] = normalized(sums, n)
        except Exception as exc:
            failures.append(exc)

    try:
        for path in paths:
            with model.new_duplex_session() as session:
                for pcm in audio_chunks(path, tail):
                    session.step(pcm)
                print(path.name, session.cache.length, "tokens", flush=True)
        if native.lib.live_read_stats(native.stats, save):
            raise RuntimeError("Failed to collect Live activations")
        if failures:
            raise RuntimeError("Incomplete calibration data") from failures[0]
        if not weights or any(not np.isfinite(v).all() for v in weights.values()):
            raise ValueError("Invalid Live activations")
        print(len(weights), "tensors,", np.count_nonzero(coverage), "of", len(coverage),
              "matrix rows/groups observed")
        return weights
    finally:
        native.lib.live_free_stats(native.stats)
        del native.stats


@torch.inference_mode()
def collect_talker(root, lines, *, mtp=False):
    from components import quant_type

    voice = load_talker(root, "auto")
    model = voice.rt.stages["acoustic" if mtp else "talker"].module
    original = model.linear
    sums, counts = {}, {}

    def observe(x, name, bias=False):
        key = ("" if mtp else "talker.") + name + ".weight"
        selected = key.startswith("mtp.") if mtp else quant_type(key, "Q8_0") is not None
        if selected:
            flat = x.reshape(-1, x.shape[-1]).float()
            sums[key] = sums.get(key, 0) + flat.square().sum(0)
            counts[key] = counts.get(key, 0) + len(flat)
        return original(x, name, bias)

    model.linear = observe
    try:
        for text in lines:
            if text.strip():
                stats = {}
                lang = "english" if text.isascii() else "chinese"
                for _ in voice.synthesize_stream([text], language=lang, stats_out=stats,
                                                 **({"seed": 43} if mtp else {})):
                    pass
                if not stats.get("eos"):
                    raise ValueError("Incomplete Talker calibration utterance")
    finally:
        del model.linear
    if len(sums) != (131 if mtp else 196):
        raise ValueError("Expected activation statistics for all Talker projections")
    print(len(sums), "projections,", min(counts.values()), "observations per projection")
    if mtp:
        return {k: (v / counts[k]).cpu().numpy()[None, :] for k, v in sums.items()}
    return {k: normalized(v.cpu().numpy()[None, :], np.array([counts[k]]))
            for k, v in sums.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-root", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--tail", type=int, default=12)
    ap.add_argument("--mtp", action="store_true", help="Collect temporal predictor input moments")
    ap.add_argument("--talker-text", type=Path)
    ap.add_argument("audio", type=Path, nargs="*")
    args = ap.parse_args()
    torch.set_num_threads(6)
    if bool(args.audio) == bool(args.talker_text) or args.tail < 0:
        ap.error("Supply either calibration WAV files or --talker-text, and a nonnegative tail")
    if args.mtp and not args.talker_text:
        ap.error("--mtp needs --talker-text")
    if args.talker_text:
        data = collect_talker(args.model_root, args.talker_text.read_text().splitlines(), mtp=args.mtp)
    else:
        data = collect(args.model_root, args.audio, args.tail)
    np.savez(args.output, **data)

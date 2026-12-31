"""Compare isolated GGML speech stages on a selected device against CPU."""

import argparse
import json
from pathlib import Path

import numpy as np

from speech import Audio, Talker


def cosine(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise RuntimeError("Nonfinite backend output")
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if not denom:
        raise RuntimeError("Empty backend output")
    return float(a @ b / denom)


def encode(args, device, pcm):
    encoder = Audio(args.model_root, device, args.threads, args.audio_profile)
    try:
        features = np.stack([encoder.encode(x) for x in pcm])
        encoder.reset()
        np.testing.assert_allclose(encoder.encode(pcm[0]), features[0], atol=1e-4, rtol=1e-3)
        return features
    finally:
        encoder.engine.close()


def synthesize(args, device, codes):
    voice = Talker(args.model_root, device, args.threads, args.talker_profile)
    try:
        pos, feedback = voice.prefix()
        hidden, logits = voice.main(130, feedback, pos)
        ids, _ = voice.mtp(hidden, int(logits[:2048].argmax()), pos, np.zeros((15, 50), np.float32))
        # Fix codec history so that sampling differences cannot affect decoder comparisons.
        pcm = np.stack([voice.decode(row, i) for i, row in enumerate(codes)])
        return hidden, logits, ids, pcm
    finally:
        voice.engine.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root", required=True, type=Path)
    p.add_argument("--device", required=True)
    p.add_argument(
        "--talker-profile", default="Q4_0", choices=["original", "Q4_0", "Q5_0", "Q8_0", "Q4_0_MTP"]
    )
    p.add_argument("--audio-profile", choices=["original", "Q8_0"], default="original")
    p.add_argument("--threads", type=int, default=6)
    args = p.parse_args()
    if args.device.lower() in ("cpu", "auto"):
        p.error("Select the accelerator to test explicitly")
    rng = np.random.default_rng(1)
    pcm = rng.normal(0, 0.02, (10, 6400)).astype(np.float32)
    codes = rng.integers(0, 2048, size=(8, 16), dtype=np.int32)
    features = [encode(args, dev, pcm) for dev in ("cpu", args.device)]
    a, b = [synthesize(args, dev, codes) for dev in ("cpu", args.device)]
    print(
        json.dumps(
            dict(
                audio_cos=cosine(*features),
                hidden_cos=cosine(a[0], b[0]),
                logits_cos=cosine(a[1], b[1]),
                matching_codes=int(np.sum(a[2] == b[2])),
                waveform_cos=cosine(a[3], b[3]),
            )
        )
    )

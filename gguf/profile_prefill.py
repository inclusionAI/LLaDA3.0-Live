"""Compare split and mixed prefill on the same embeddings and generated histories."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from native import Cache, PROFILES
from run import audio_chunks
from session import Thinker


def trace(model, path, tail):
    blocks = []
    with model.new_duplex_session() as session:
        prefix = session.protocol.system_ids(session.prompt["text"])
        generate = session.generate

        def capture(ids, offset, vectors):
            reply = generate(ids, offset, vectors)
            blocks.append((ids, offset, vectors, reply))
            return reply

        with patch.object(session, "generate", capture):
            for pcm in audio_chunks(path, tail):
                session.step(pcm)
    return prefix, blocks


def measure(model, traces, split):
    times, decisions = [], []
    for prefix, blocks in traces:
        capacity = len(prefix) + sum(len(ids) + len(tokens) for ids, _, _, tokens in blocks)
        cache = Cache(model.native, max(1024, capacity), model.threads)
        try:
            cache.feed(prefix, output=False)
            for ids, off, audio, tokens in blocks:
                start = perf_counter()
                if split:
                    cache.feed(ids[:off], output=False)
                    cache.feed(audio, audio=True, output=False)
                    scores = cache.feed(ids[off + 5:])
                else:
                    scores = cache.prefill(ids, off, audio)
                times.append(1000 * (perf_counter() - start))
                scores[156894] = -np.inf
                decisions.append(int(scores.argmax()))
                cache.feed(tokens, output=False)
        finally:
            cache.close()
    return times, decisions


def benchmark(model, traces, repeats):
    samples = {"mixed": [], "split": []}
    mismatches = 0
    for r in range(repeats + 1):
        pair = []
        for mode in (("split", "mixed") if r % 2 else ("mixed", "split")):
            times, decisions = measure(model, traces, mode == "split")
            pair.append(decisions)
            if r:
                samples[mode].extend(times)
        if r:
            mismatches += sum(a != b for a, b in zip(*pair))
    return {
        "chunks": sum(len(blocks) for _, blocks in traces),
        "samples_per_path": len(samples["mixed"]),
        "first_token_mismatches": mismatches,
        "prefill_ms_p50_p95_p99": {
            key: np.percentile(times, [50, 95, 99]).round(3).tolist()
            for key, times in samples.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--profile", choices=["BF16", *PROFILES], default="Q4_K_M")
    parser.add_argument("--tail", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=4)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu-layers", type=int, default=100)
    parser.add_argument("audio", nargs="+", type=Path)
    args = parser.parse_args()
    if args.tail < 0 or args.repeat < 1 or args.threads < 1:
        parser.error("Expected nonnegative tail, positive repeat and thread counts")
    device = "cpu" if args.device == "auto" and args.gpu_layers == 0 else args.device
    model = Thinker(args.model_root, args.profile, device, args.gpu_layers, args.threads,
                    thinker_device=device)
    traces = [trace(model, path, args.tail) for path in args.audio]
    print(json.dumps(benchmark(model, traces, args.repeat)))

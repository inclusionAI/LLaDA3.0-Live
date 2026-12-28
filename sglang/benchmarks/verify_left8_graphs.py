"""Validate batched Left8 GPU replay against the single-stream encoder."""

import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.llada_live_frontend import LLaDA3LiveAudio
from duplex_live.left8_graphs import Left8Graphs


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    audio = LLaDA3LiveAudio(
        "cuda:0",
        os.environ["DUPLEX_LLADA_LIVE_MODEL"],
    )
    engine = Left8Graphs(audio, 8)
    source = os.environ.get("DUPLEX_WEB_TEST_SOURCE_0") or os.environ["DUPLEX_SAMPLE_AUDIO"]
    wave, rate = sf.read(source, dtype="float32")
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    wave = resample_poly(wave, 16000, rate).astype(np.float32)
    chunks = np.pad(wave, (0, (-len(wave)) % 6400)).reshape(-1, 6400)
    checked = 0
    for size in range(1, 9):
        for i in range(size):
            audio.open_context((i, "graph"))
            audio.open_context((i, "ref"))
        contexts = [audio.contexts[i, "graph"] for i in range(size)]
        for step in range(15):
            idx = [(step + 4 * i) % len(chunks) for i in range(size)]
            if step % 2:
                contexts.reverse()
                idx.reverse()
            waves = [chunks[j] for j in idx]
            if step == 7:
                waves[0] = np.zeros_like(waves[0])
            actual, finite, timing = engine.encode(contexts, waves)
            assert all(finite)
            for j, (ctx, row) in enumerate(zip(contexts, waves)):
                i = next(k for k in range(size) if audio.contexts[k, "graph"] is ctx)
                expected, _ = audio.encode(row, sid=(i, "ref"))
                assert torch.equal(actual[j], expected), (step, size, j)
                assert ctx.audit[-1] == audio.context_audit[i, "ref"]
                checked += 1
            if step == 8:
                retained = actual
                snapshot = actual.clone()
            if step > 8:
                assert torch.equal(retained, snapshot)
        for i in range(size):
            audio.close_context((i, "ref"))
            audio.close_context((i, "graph"))
        print(size, timing)
    print(f"PASS {checked} embeddings, {len(engine.graphs)} graphs, {engine.counts}")


if __name__ == "__main__":
    main()

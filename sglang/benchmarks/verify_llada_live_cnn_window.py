"""Compare CNN-cache serving embeddings to a user-supplied reference encoder."""

import argparse
import importlib.util
import json
import os
import sys
from math import gcd
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.llada_live_frontend import LLaDA3LiveAudio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument(
        "--output", default="results/cnn_window_alignment.json", type=Path
    )
    args = parser.parse_args()
    assert os.environ["DUPLEX_LLADA_LIVE_AUDIO_MODE"] == "cnn_left8"
    torch.set_num_threads(1)
    audio = LLaDA3LiveAudio(
        "cuda:0",
        os.environ["DUPLEX_LLADA_LIVE_MODEL"],
    )
    spec = importlib.util.spec_from_file_location(
        "reference_cnn_window", args.reference
    )
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    with torch.inference_mode():
        reference_audio = SimpleNamespace(
            audio_encoder=audio.encoder, multi_modal_projector=audio.projector
        )
        reference_context = reference.LeftContextEncoder(reference_audio, 8)
        wave, rate = sf.read(args.audio, dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if rate != 16000:
            common = gcd(rate, 16000)
            wave = resample_poly(wave, 16000 // common, rate // common)
        chunks = np.pad(wave, (0, (-len(wave)) % 6400)).reshape(-1, 6400)
        assert len(chunks) >= 4
        audio.open_context("a")
        audio.open_context("b")
        audits, maximum, first = [], 0.0, None
        for i in range(50):
            # Arrival order deliberately differs from source offset order.
            index = ([0, 3, 3, 1][i] if i < 4 else i) % len(chunks)
            value, _ = audio.encode(chunks[index], sid="a")
            features = audio.extractor(
                chunks[index],
                sampling_rate=16000,
                padding=False,
                truncation=False,
                return_tensors="np",
            ).input_features[0]
            mel = torch.nn.functional.pad(torch.as_tensor(features).float(), (0, 60))[
                None
            ]
            expected = reference_context.encode(mel, 40)[0]
            maximum = max(
                maximum, (value.float() - expected.float()).abs().max().item()
            )
            assert torch.equal(value, expected), (i, maximum)
            audit = dict(audio.context_audit["a"])
            assert audit == reference_context.audit[-1], (i, audit)
            assert audit["visible_chunks"] == min(i + 1, 9)
            assert audit["first_visible_chunk"] == max(0, i - 8)
            assert audit["emitted_tokens"] == 5
            audits.append(audit)
            if i == 0:
                first = value.clone()
            if i == 12:
                other, _ = audio.encode(chunks[0], sid="b")
                assert torch.equal(other, first)
                assert audio.context_audit["b"]["visible_chunks"] == 1
        audio.close_context("a")
        audio.open_context("a")
        reset, _ = audio.encode(chunks[0], sid="a")
        assert torch.equal(reset, first)
        assert audio.context_audit["a"]["visible_chunks"] == 1
        audio.close_context("a")
        audio.close_context("b")
        assert not audio.contexts and not audio.context_audit
    result = dict(
        passed=True,
        reference=str(args.reference),
        chunks=50,
        max_abs=maximum,
        bit_identical=True,
        repeated_and_noncontiguous_slices=True,
        session_isolation=True,
        reset=True,
        cleanup=True,
        mode="cnn_left8",
        transformer_kv_cache=False,
        audits=audits,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(
        "CNN_WINDOW_ALIGNMENT_PASS",
        json.dumps({k: v for k, v in result.items() if k != "audits"}),
    )


if __name__ == "__main__":
    main()

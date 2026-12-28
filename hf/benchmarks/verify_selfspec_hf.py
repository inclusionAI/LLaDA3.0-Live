"""Strict Live HF loading, audio/text parity and retained-prefix generation."""

import argparse
import json
from math import gcd
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hf_duplex import load_tokenizer  # noqa: E402
from llada_live_thinker import LLaDA3LiveForConditionalGeneration, LLaDA3LiveProcessor  # noqa: E402


def verify_duplex(model, tokenizer, wave):
    """Check the public call API across Left8 eviction, clean KV, and reset."""
    samples = wave[:64000]
    frames = np.pad(samples, (0, 24 * 6400 - len(samples))).reshape(-1, 6400)
    with model.new_duplex_session() as ref:
        eager = [ref._encode(frame) for frame in frames[:12]]
    model.prepare_duplex_audio()
    with model.new_duplex_session(tokenizer) as replay:
        for frame, expected in zip(frames, eager):
            torch.testing.assert_close(replay._encode(frame), expected)

    report = {}
    for mode, sampling in (
        ("self_spec", "greedy"),
        ("ar", "greedy"),
        ("self_spec", "rejection"),
    ):
        options = dict(mode=mode, sampling=sampling, seed=123)
        with model.new_duplex_session(tokenizer, **options) as call:
            tokens = []
            sampled = 0
            before = call.cache.length
            for bad in (np.zeros(6399), np.full(6400, np.nan)):
                try:
                    call.step(bad)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Accepted invalid audio")
                assert call.cache.length == before and call.audio.seen == 0
            spoken = tasks = 0
            for i, frame in enumerate(frames):
                row = call.step(frame)
                assert row["stats"]["mode"] == mode
                assert row["stats"]["sampling"] == sampling
                tokens.append(row["token_ids"])
                sampled += row["stats"].get("sampled_rounds", 0)
                assert row["stats"]["prefix_tokens"] == before
                assert row["cache_tokens"] > before
                before = row["cache_tokens"]
                assert row["seq"] == i and not row["protocol_errors"], row
                assert row["audio_context"]["visible_chunks"] == min(9, i + 1)
                assert row["audio_context"]["emitted_tokens"] == 5
                assert row["raw"].endswith("<|im_end|>")
                assert "<delegation>" not in row["text"]
                spoken += bool(row["text"])
                tasks += len(row["delegations"])
            report[mode if sampling == "greedy" else sampling] = dict(
                chunks=len(frames),
                spoken_chunks=spoken,
                tasks=tasks,
                sampled_rounds=sampled,
            )
        if sampling == "rejection":
            if spoken:
                assert sampled
            with model.new_duplex_session(tokenizer, **options) as repeat:
                assert [repeat.step(frame)["token_ids"] for frame in frames] == tokens
        assert call.cache is None and not call.audio.history
    with model.new_duplex_session(tokenizer) as fresh:
        first = fresh.step(np.zeros(6400, dtype=np.float32))
        assert first["stats"]["mode"] == "ar" and first["stats"]["sampling"] == "greedy"
        assert first["seq"] == 0 and first["state"] in ("listen", "silence")
        assert not first["delegations"] and not first["protocol_errors"]
    print("HF_DUPLEX_PASS", report, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--duplex", action="store_true", help="Check E40 streaming protocol"
    )
    args = parser.parse_args()
    model, loading = LLaDA3LiveForConditionalGeneration.from_pretrained(
        args.model,
        dtype="auto",
        device_map={"": 0},
        local_files_only=True,
        output_loading_info=True,
    )
    assert not loading["missing_keys"] and not loading["unexpected_keys"], loading
    assert type(model).__name__ == "LLaDA3LiveForConditionalGeneration"
    right = [p for n, p in model.named_parameters() if n.endswith("_conv1d_right.weight")]
    assert right and all(p.dtype == torch.float32 for p in right)
    assert model.thinker.audio_encoder.conv1.weight.dtype == torch.bfloat16
    model.eval()
    tok = load_tokenizer(args.model)
    raw_tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    for text in (
        "你好，请介绍自己。",
        "<silence><|im_end|>",
        "<delegation>查询天气</delegation>",
        "12345678901234567890 / https://example.com/a/b?q=1",
    ):
        assert (
            tok.encode(text, add_special_tokens=False)
            == raw_tok.encode(text, add_special_tokens=False).ids
        )
    text = "<|im_start|>user\n你好，请用一句话介绍自己。<|im_end|>\n<|im_start|>assistant\n"
    text_ids = torch.tensor([tok.encode(text, add_special_tokens=False)], device="cuda")
    wave, sr = sf.read(args.audio, dtype="float32")
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    wave = wave[: sr * 4]
    if sr != 16000:
        factor = gcd(sr, 16000)
        wave = resample_poly(wave, 16000 // factor, sr // factor).astype("float32")
    processor = LLaDA3LiveProcessor.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False
    )
    audio = processor(
        audio=wave[:32000],
        sampling_rate=16000,
        instruction="请转录音频内容",
        return_tensors="pt",
    ).to("cuda")
    cases = {}
    for name, inputs in (("text", {"input_ids": text_ids}), ("audio", dict(audio))):
        results = {}
        for graph in (False, True):
            for mode in ("generate", "generate_self_spec"):
                began = time.perf_counter()
                reply = getattr(model, mode)(
                    **inputs, max_new_tokens=24, use_cuda_graph=graph, return_stats=True
                )
                torch.cuda.synchronize()
                ids = reply.sequences[0, inputs["input_ids"].shape[1] :].tolist()
                results[f"{mode}_graph_{graph}"] = dict(
                    ids=ids,
                    raw=tok.decode(ids, skip_special_tokens=False),
                    stats=reply.stats,
                    wall_ms=(time.perf_counter() - began) * 1000,
                )
        reference = next(iter(results.values()))["ids"]
        assert all(row["ids"] == reference for row in results.values()), (name, results)
        cases[name] = results
        print(
            "HF_PARITY_PASS", name, json.dumps(results, ensure_ascii=False), flush=True
        )
    streams = {}
    second = torch.tensor(
        [
            tok.encode(
                "\n<|im_start|>user\n你能听见吗？<|im_end|>\n<|im_start|>assistant\n",
                add_special_tokens=False,
            )
        ],
        device="cuda",
    )
    for mode in ("generate", "generate_self_spec"):
        cache = model.new_cache(512)
        rows = []
        for ids in (text_ids, second):
            before = cache.length
            reply = getattr(model, mode)(
                input_ids=ids,
                past_key_values=cache,
                max_new_tokens=8,
                use_cuda_graph=False,
                return_stats=True,
            )
            output = reply.sequences[0, ids.shape[1] :].tolist()
            assert cache.length == before + ids.shape[1] + len(output)
            rows.append(
                dict(ids=output, before=before, after=cache.length, stats=reply.stats)
            )
        streams[mode] = rows
    assert [row["ids"] for row in streams["generate"]] == [
        row["ids"] for row in streams["generate_self_spec"]
    ], streams
    cache = model.new_cache(512)
    try:
        model.generate_self_spec(
            input_ids=text_ids,
            past_key_values=cache,
            use_cuda_graph=True,
            max_new_tokens=8,
        )
    except ValueError as error:
        assert "Retained HF caches" in str(error)
    else:
        raise AssertionError(
            "Retained-cache graph capture must fail before resetting history"
        )
    assert cache.length == 0
    loading = {
        key: sorted(value) if isinstance(value, set) else value
        for key, value in loading.items()
    }
    report = dict(
        passed=True,
        loading=loading,
        tokenizer_ids_preserved=True,
        fp32_right_convolution=True,
        cases=cases,
        streams=streams,
        retained_graph_capture_rejected=True,
    )
    if args.duplex:
        report["duplex"] = verify_duplex(model, tok, wave)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("LIVE_SELFSPEC_HF_VALIDATION_PASS", str(args.output), flush=True)


if __name__ == "__main__":
    main()

"""Compare AR and CLOVER on identical Live streaming sessions and standalone requests."""

import argparse
import json
from math import gcd
import os
from pathlib import Path
import sys
import uuid

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.duplex_protocol import MAX_DUPLEX_TOKENS  # noqa: E402
from duplex_live.processing_llada_live import LLaDA3LiveProcessor  # noqa: E402
from duplex_live.selfspec_frontend import SelfSpecFrontend  # noqa: E402


def compare_streaming(clover, ar_url, wave, lanes=1, chunks=24):
    """Exercise the full adapter past the first Left8 eviction."""
    if clover.info["speculative_algorithm"] != "CLOVER":
        raise ValueError("Expected a CLOVER candidate")
    ar = SelfSpecFrontend(engine_url=ar_url)
    sessions = [uuid.uuid4().hex for _ in range(lanes)]
    try:
        if ar.info["speculative_algorithm"] is not None:
            raise ValueError("Expected an AR reference")
        for sid in sessions:
            first = clover.open(sid)["system_prompt"]
            ar.open(sid)
            assert clover.session_systems[sid][0] == ar.session_systems[sid][0]
            assert first["text"].count("当前日期（北京时间）") == 1
        samples = wave[: min(64000, 6400 * chunks)]
        frames = np.pad(samples, (0, chunks * 6400 - len(samples))).reshape(-1, 6400)
        responses = 0
        previous = []
        warnings = []
        for i, frame in enumerate(frames):

            def submit(frontend):
                return [frontend.step_async(sid, frame, "") for sid in sessions]

            candidate = submit(clover)
            reference = submit(ar)
            for lane, (left, right) in enumerate(zip(candidate, reference)):
                actual, expected = left.result(120), right.result(120)
                assert actual["token_ids"] == expected["token_ids"], (
                    i,
                    lane,
                    actual["raw"],
                    expected["raw"],
                )
                assert actual["protocol_errors"] == expected["protocol_errors"]
                if actual["protocol_errors"]:
                    warnings.append(
                        dict(index=i, lane=lane, errors=actual["protocol_errors"])
                    )
                for result in (actual, expected):
                    assert result["timing_ms"]["batch_size"] == lanes
                    # The previous bonus has no KV yet. Including it in the
                    # cached length skips its causal state on the next turn.
                    if i:
                        assert (
                            result["engine_metrics"]["cached_tokens"]
                            == previous[lane] - 1
                        )
                audit = actual["audio_context"]
                assert audit == expected["audio_context"]
                assert audit["visible_chunks"] == min(i + 1, 9)
                assert audit["first_visible_chunk"] == max(0, i - 8)
                assert audit["emitted_tokens"] == 5
                responses += bool(actual["text"])
            previous = [ar.tokens[sid] for sid in sessions]
        print("LEFT8_STREAM_MATCH", len(frames) * lanes, "spoken chunks", responses)
        return dict(
            chunks=chunks, lanes=lanes, spoken=responses, protocol_warnings=warnings
        )
    finally:
        ar.stop()
        for sid in sessions:
            clover.close(sid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--stream-only", action="store_true")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ar-url", default="http://127.0.0.1:18897")
    parser.add_argument("--clover-url", default="http://127.0.0.1:18895")
    parser.add_argument("--lanes", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--chunks", type=int, default=24)
    args = parser.parse_args()
    if args.chunks < 1:
        parser.error("Expected a positive chunk count")
    os.environ["DUPLEX_LLADA_LIVE_MODEL"] = str(args.model)
    frontend = SelfSpecFrontend(engine_url=args.clover_url)
    try:
        system, _ = frontend.prepare_system_prompt(None)
        ids = system + frontend.chunk
        offset = len(system) + frontend.chunk.index(
            frontend.tokenizer.convert_tokens_to_ids("<|audio_pad|>")
        )
        mel = frontend.extractor(
            np.zeros(6400, np.float32),
            sampling_rate=16000,
            padding=False,
            truncation=False,
            return_tensors="np",
        ).input_features[0]
        cases = [
            dict(
                name="duplex_silence",
                payload=dict(
                    input_ids=ids,
                    audio_data=[
                        dict(
                            format="llada3_live_features_v1",
                            feature_length=40,
                            offset=offset,
                            input_features=np.pad(mel, ((0, 0), (0, 60))).tolist(),
                        )
                    ],
                    sampling_params=dict(
                        temperature=0,
                        max_new_tokens=MAX_DUPLEX_TOKENS,
                        stop_token_ids=[157198],
                        skip_special_tokens=False,
                        no_stop_trim=True,
                    ),
                ),
            )
        ]
        wave, sr = sf.read(args.audio, dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if sr != 16000:
            factor = gcd(sr, 16000)
            wave = resample_poly(wave, 16000 // factor, sr // factor).astype("float32")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = {}
        if frontend.audio_graphs:
            report["stream"] = compare_streaming(
                frontend, args.ar_url, wave, args.lanes, args.chunks
            )
        if args.stream_only:
            if "stream" not in report:
                parser.error("--stream-only requires cnn_left8")
            args.output.write_text(json.dumps(report, indent=2))
            print(report)
            return
        processor = LLaDA3LiveProcessor.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=False
        )
        audio = processor(
            audio=wave[:32000],
            sampling_rate=16000,
            instruction="请转录音频内容",
            return_tensors="pt",
        )
        positions = audio["audio_input_mask"][0].nonzero().flatten()
        cases.append(
            dict(
                name="asr",
                payload=dict(
                    input_ids=audio["input_ids"][0].tolist(),
                    audio_data=[
                        dict(
                            format="llada3_live_features_v1",
                            offset=int(positions[0]),
                            feature_length=int(audio["audio_input_feature_lengths"][0]),
                            input_features=audio["audio_input_features"][0].tolist(),
                        )
                    ],
                    sampling_params=dict(
                        temperature=0,
                        max_new_tokens=40,
                        stop_token_ids=[157198],
                        skip_special_tokens=False,
                        no_stop_trim=True,
                    ),
                ),
            )
        )
        text = "<|im_start|>user\n你好，请用一句话介绍自己。<|im_end|>\n<|im_start|>assistant\n"
        cases.append(
            dict(
                name="text",
                payload=dict(
                    input_ids=frontend.tokenizer.encode(text, add_special_tokens=False),
                    sampling_params=dict(
                        temperature=0,
                        max_new_tokens=24,
                        stop_token_ids=[157198],
                        skip_special_tokens=False,
                        no_stop_trim=True,
                    ),
                ),
            )
        )
        # The public overlay does not require an upstream examples checkout.
        import httpx

        with httpx.Client(trust_env=False, timeout=120) as client:
            for case in cases:
                rows = []
                for url in (args.ar_url, args.clover_url):
                    result = client.post(
                        url.rstrip("/") + "/generate", json=case["payload"]
                    )
                    result.raise_for_status()
                    rows.append(result.json()["output_ids"])
                if not rows[0] or rows[0] != rows[1]:
                    raise AssertionError((case["name"], rows))
                report[case["name"]] = dict(matched=True, tokens=len(rows[0]))
        args.output.write_text(json.dumps(report, indent=2))
        if report.get("stream", {}).get("protocol_warnings"):
            raise AssertionError(report["stream"]["protocol_warnings"])
    finally:
        frontend.stop()


if __name__ == "__main__":
    main()

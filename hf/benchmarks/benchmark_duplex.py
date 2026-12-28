"""Compare single-stream duplex decisions with identical preloaded 400 ms frames."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hf_duplex import audio_chunks, load_model  # noqa: E402

MODES = {
    "ar": {},
    "self_spec": {"mode": "self_spec"},
    "rejection": {"mode": "self_spec", "sampling": "rejection"},
}


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def summarize(rows):
    if not rows:
        return None
    ms = np.array([row["ms"] for row in rows])
    seconds = ms.sum() / 1000
    speech = sum(row["text_tokens"] for row in rows)
    tokens = sum(row["tokens"] for row in rows)
    verify = sum(row["verify"] for row in rows)
    return dict(
        chunks=len(rows),
        mean_ms=ms.mean(),
        p50_ms=np.percentile(ms, 50),
        p95_ms=np.percentile(ms, 95),
        p99_ms=np.percentile(ms, 99),
        max_ms=ms.max(),
        late=int((ms >= 400).sum()),
        rtf=ms.mean() / 400,
        chunks_per_second=len(rows) / seconds,
        text_tokens=speech,
        output_tokens=tokens,
        text_tokens_per_second=speech / seconds,
        output_tokens_per_second=tokens / seconds,
        verify_rounds=verify,
        accepted_per_verify=(
            sum(row["accepted"] for row in rows) / verify if verify else None
        ),
        sampled_rounds=sum(row["sampled"] for row in rows),
        corrections=sum(row["corrections"] for row in rows),
        protocol_errors=sum(bool(row["errors"]) for row in rows),
    )


def run(model, frames, mode, seed, capacity, include_text):
    start = now()
    rows = []
    with model.new_duplex_session(**MODES[mode], seed=seed, capacity=capacity) as call:
        setup = (now() - start) * 1000
        for seq, wave in enumerate(frames):
            before = call.cache.length
            start = now()
            result = call.step(wave)
            ms = (now() - start) * 1000
            stats = result["stats"]
            assert stats["prefix_tokens"] == before
            assert stats["cache_tokens"] == call.cache.length > before
            assert result["seq"] == seq and result["chunk_eos"]
            row = dict(
                ms=ms,
                seq=seq,
                state=result["state"],
                cache_tokens=call.cache.length,
                text_tokens=len(result["text_token_ids"]),
                tokens=len(result["token_ids"]),
                verify=stats["forwards"]["verify"],
                accepted=sum(stats["accepted"]),
                sampled=stats.get("sampled_rounds", 0),
                corrections=stats.get("corrections", 0),
                errors=result["protocol_errors"],
            )
            if include_text:
                row["text"] = result["text"]
            rows.append(row)
    return dict(mode=mode, seed=seed, setup_ms=setup, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument(
        "--audio",
        nargs="+",
        type=Path,
        required=True,
        help="One independent call per WAV",
    )
    p.add_argument(
        "--chunks",
        nargs="+",
        type=int,
        required=True,
        help="Total chunks per WAV, padded with silence",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--capacity", type=int, default=32768)
    p.add_argument(
        "--text", action="store_true", help="Include spoken text in the report"
    )
    p.add_argument("--no-audio-graph", action="store_true")
    args = p.parse_args()
    if len(args.chunks) != len(args.audio) or min(args.chunks) < 1 or args.repeats < 1:
        p.error("Specify one positive chunk count per audio and at least one repeat")
    if torch.cuda.device_count() != 1:
        p.error("Select one GPU with CUDA_VISIBLE_DEVICES")
    silence = np.zeros(6400, dtype=np.float32)
    cases = []
    for path, n in zip(args.audio, args.chunks):
        wave = list(audio_chunks(path, tail=0))
        cases.append((wave + [silence] * max(0, n - len(wave)))[:n])
    model = load_model(args.model.resolve())
    report = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        capacity=args.capacity,
        audio_graph=not args.no_audio_graph,
        chunks=args.chunks,
        seed=args.seed,
        runs=[],
        summary={},
    )
    if not args.no_audio_graph:
        model.prepare_duplex_audio()
    for mode in MODES:
        # Trigger speech and rejection kernels in a disposable session.
        warm = run(
            model, cases[0][:32] + [silence] * 16, mode, args.seed, args.capacity, False
        )
        print("warm", mode, summarize(warm["rows"]), flush=True)
    for rep in range(args.repeats):
        order = list(MODES)
        for mode in order[rep % 3 :] + order[: rep % 3]:
            for case, frames in enumerate(cases):
                trial = run(
                    model, frames, mode, args.seed + rep, args.capacity, args.text
                )
                report["runs"].append(dict(case=case, repeat=rep, **trial))
                print(mode, rep, case, summarize(trial["rows"]), flush=True)
                args.output.write_text(json.dumps(report, ensure_ascii=False))
    for mode in MODES:
        runs = [r for r in report["runs"] if r["mode"] == mode]
        rows = [x for r in runs for x in r["rows"]]
        report["summary"][mode] = dict(
            all=summarize(rows),
            opening=summarize([x for x in rows if x["seq"] < 2]),
            speaking=summarize([x for x in rows if x["text_tokens"]]),
            full_payload=summarize([x for x in rows if x["text_tokens"] == 5]),
            quiet=summarize([x for x in rows if x["state"] in ("silence", "listen")]),
        )
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("Saved", args.output)


if __name__ == "__main__":
    main()

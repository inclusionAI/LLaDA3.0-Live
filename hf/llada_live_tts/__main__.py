"""Stream a single utterance to a WAV file with the local HF Talker."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .modeling_talker import LLaDA3LiveTalker, ReindexConfig, resolve_language


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--device",
        default="auto",
        help="auto selects cuda:0 when available, otherwise cpu",
    )
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--text", required=True)
    parser.add_argument("--speaker", default="llada_female")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--instruct", default="")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument(
        "--warm", action="store_true", help="Cache the speaker prefix before timing"
    )
    parser.add_argument("--no-tn", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.threads < 1 or not args.text.strip():
        parser.error("Expected positive --threads and nonempty --text")
    torch.set_num_threads(args.threads)
    engine = LLaDA3LiveTalker.from_pretrained(
        args.model,
        device=args.device,
        config=ReindexConfig(enable_tn=not args.no_tn),
    )
    if args.warm:
        engine.prewarm(
            speaker=args.speaker,
            language=resolve_language(args.language, args.text).runtime_lang_arg,
            instruct=args.instruct,
        )
    stream(engine, args)


def stream(engine, args):
    metrics = {}
    gaps = []
    previous = None
    start = time.perf_counter()
    frames = 0
    with sf.SoundFile(args.out, "w", 24000, 1, format="WAV", subtype="PCM_16") as f:
        for samples in engine.synthesize_stream(
            args.text,
            language=args.language,
            speaker=args.speaker,
            instruct=args.instruct,
            seed=args.seed,
            stats_out=metrics,
        ):
            now = time.perf_counter()
            if previous is not None:
                gaps.append(1000 * (now - previous))
            previous = now
            if samples.size != 1920 or not np.isfinite(samples).all():
                raise RuntimeError("Invalid PCM frame")
            f.write(samples.reshape(-1))
            frames += 1
    if not frames:
        raise RuntimeError("No speech produced")
    elapsed = time.perf_counter() - start
    print(
        json.dumps(
            dict(
                device=str(engine.rt.device),
                frames=frames,
                eos=metrics.get("eos"),
                ttfa_ms=metrics.get("ttfa_ms"),
                rtf=elapsed / (0.08 * frames),
                wall_seconds=elapsed,
                gap_p99_ms=float(np.percentile(gaps, 99)) if gaps else None,
                gap_max_ms=max(gaps, default=None),
                evictions=metrics.get("evictions"),
                forced_chunk_advances=metrics.get("forced_chunk_advances"),
                silence_early_stops=metrics.get("silence_early_stops"),
            )
        )
    )
    if not metrics.get("eos"):
        raise RuntimeError("Synthesis ended before EOS")


if __name__ == "__main__":
    main()

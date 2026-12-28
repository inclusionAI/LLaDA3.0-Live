"""Stream a single utterance to a WAV file with a selected Talker backend."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/talker"))
from infer_reindex import LLaDA3LiveTalker, ReindexConfig  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["torch", "sglang"], default="torch")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--device", default="cpu", help="PyTorch device, e.g. cpu or cuda"
    )
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--text", required=True)
    parser.add_argument("--speaker", default="llada_female")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--instruct", default="")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--no-tn", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.threads < 1 or not args.text.strip():
        parser.error("Expected positive --threads and nonempty --text")
    torch.set_num_threads(args.threads)
    if args.backend == "sglang":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    engine = LLaDA3LiveTalker(
        args.model,
        ReindexConfig(enable_tn=not args.no_tn),
        backend=args.backend,
        device=args.device,
    )
    adapters = {}
    if args.backend == "sglang":
        from duplex_live.mtp_sglang import attach_sglang

        adapters = attach_sglang(engine.rt, 1, 0)
    try:
        if args.backend == "sglang":
            engine.rt.prewarm(
                speaker=args.speaker, language=args.language, instruct=args.instruct
            )
            list(
                engine.synthesize_stream(
                    "你好。", language="chinese", speaker=args.speaker
                )
            )
            for adapter in adapters.values():
                adapter.warm()
        stream(engine, args)
    finally:
        for adapter in adapters.values():
            adapter.stop()


def stream(engine, args):
    metrics = {}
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
            if samples.size != 1920 or not np.isfinite(samples).all():
                raise RuntimeError("Invalid PCM frame")
            f.write(samples.reshape(-1))
            frames += 1
    if not frames:
        raise RuntimeError("No speech produced")
    print(
        json.dumps(
            dict(
                backend=args.backend,
                device=str(engine.rt.device),
                frames=frames,
                eos=metrics.get("eos"),
                ttfa_ms=metrics.get("ttfa_ms"),
                rtf=(time.perf_counter() - start) / (0.08 * frames),
            )
        )
    )
    if not metrics.get("eos"):
        raise RuntimeError("Synthesis ended before EOS")


if __name__ == "__main__":
    main()

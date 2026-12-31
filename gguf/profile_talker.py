"""Measure streaming Talker service time without network or playback."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from speech import Talker


def profile(voice, text, language):
    native = isinstance(voice, Talker)
    cuda = not native and voice.rt.device.type == "cuda"
    if cuda:
        import torch
    calls = {key: [] for key in ("talker", "acoustic", "decoder")}

    def timestamp():
        if not cuda:
            return perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def timed(name, fn):
        def run(*args, **kwargs):
            start = timestamp()
            result = fn(*args, **kwargs)
            if native and name == "talker" and len(calls[name]) > len(calls["acoustic"]):
                # A segment EOS has no associated MTP step or audio packet.
                calls[name].pop()
            calls[name].append((start, timestamp()))
            return result
        return run

    packets, stats = [], {}
    with ExitStack() as stack:
        if native:
            for method, name in [("main", "talker"), ("mtp", "acoustic"), ("decode", "decoder")]:
                stack.enter_context(patch.object(voice, method, timed(name, getattr(voice, method))))
        else:
            stages = voice.rt.stages
            for name in ("talker", "acoustic"):
                stage = stages[name]
                stack.enter_context(patch.object(stage, "run", timed(name, stage.run)))
            decoder = stages["acoustic"].module.decoder
            stack.enter_context(patch.object(decoder, "forward", timed("decoder", decoder.forward)))
        start = perf_counter()
        for packet in voice.synthesize_stream([text], language=language, stats_out=stats):
            packets.append(perf_counter() - start)
            if packet.size != 1920 or not np.isfinite(packet).all():
                raise RuntimeError("Invalid audio")
        duration = perf_counter() - start
    if len(packets) < 2 or not stats.get("eos"):
        raise RuntimeError("Use a complete utterance with at least two frames")
    if cuda:
        torch.cuda.synchronize()

    def elapsed(name):
        return np.array([a.elapsed_time(b) if cuda else (b - a) * 1000
                         for a, b in calls[name]])

    def percentiles(ms):
        return np.round(np.percentile(ms, [50, 95]), 2).tolist()

    # Exclude the first packet and any final Talker-only EOS step.
    n = len(packets)
    decoder_ms = elapsed("decoder")[1:n]
    acoustic_ms = elapsed("acoustic")[1:n]
    return dict(frames=n, segments=stats.get("segments"), first_ms=round(packets[0] * 1000, 2),
                rtf=round(duration / (0.08 * n), 3),
                steady_ms_p50_p95=dict(
                    packet=percentiles(np.diff(packets) * 1000),
                    talker=percentiles(elapsed("talker")[1:n]),
                    mtp_and_feedback=percentiles(acoustic_ms if native else acoustic_ms - decoder_ms),
                    waveform=percentiles(decoder_ms)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-root", type=Path, required=True)
    ap.add_argument("--talker-profile", choices=["original", "Q4_0", "Q5_0", "Q8_0", "Q4_0_MTP"], default="Q4_0")
    ap.add_argument("--engine", choices=["ggml", "torch"], default="ggml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--language", choices=["chinese", "english"], default="english")
    ap.add_argument("text")
    args = ap.parse_args()
    if args.engine == "torch":
        import torch
        from reference import load_talker
        torch.set_num_threads(args.threads)
        talker = load_talker(args.model_root, args.device, args.talker_profile)
    else:
        talker = Talker(args.model_root, args.device, args.threads, args.talker_profile)
    talker.prewarm(language=args.language)
    print(json.dumps(profile(talker, args.text, args.language)))

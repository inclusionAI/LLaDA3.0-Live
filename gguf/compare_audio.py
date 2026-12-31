"""Replay the same utterances through both audio profiles with independent AR histories."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from run import audio_chunks
from session import Thinker
from speech import Audio


def replay(model, audio, frames):
    model.audio = audio
    with model.new_duplex_session() as call:
        for pcm in frames:
            start = perf_counter()
            vector = audio.encode(pcm)
            encoded = perf_counter()
            ids, off = call.protocol.chunk_ids(audio.seen == 1)
            tokens = call.generate(ids, off, vector)
            model.native.lib.live_sync(call.cache.handle)
            end = perf_counter()
            yield vector, call.protocol.parse(tokens), [1000 * (encoded - start), 1000 * (end - start)]


def compare(args):
    model = Thinker(
        args.model_root, args.profile, args.device, args.gpu_layers, args.threads, thinker_device=args.device
    )
    encoders = [model.audio, Audio(args.model_root, args.device, args.threads, "Q8_0")]
    cosines, states, exact, texts, goals = [], [], [], [], []
    errors = [0, 0]
    times = [[], []]
    for path in args.audio:
        frames = list(audio_chunks(path, args.tail))
        for r in range(args.repeat + 1):
            pair = [None, None]
            for i in range(2) if r % 2 == 0 else (1, 0):
                pair[i] = list(replay(model, encoders[i], frames))
                if r:
                    times[i].extend(ms for _, _, ms in pair[i])
            if r:
                continue
            summaries = []
            for i, result in enumerate(pair):
                events = [e for _, e, _ in result]
                errors[i] += sum(bool(e["protocol_errors"]) for e in events)
                summaries.append(
                    ("".join(e["text"] for e in events), [goal for e in events for goal in e["delegations"]])
                )
            texts.append(summaries[0][0] == summaries[1][0])
            goals.append(summaries[0][1] == summaries[1][1])
            if args.show_text:
                print(json.dumps([path.name, summaries], ensure_ascii=False), flush=True)
            for (a, x, _), (b, y, _) in zip(*pair, strict=True):
                cosines.append(float(np.vdot(a, b) / max(1e-20, np.linalg.norm(a) * np.linalg.norm(b))))
                states.append(x["state"] == y["state"])
                exact.append(x["token_ids"] == y["token_ids"])
    print(
        json.dumps(
            {
                "clips": len(texts),
                "chunks": len(states),
                "same_text": sum(texts),
                "same_tasks": sum(goals),
                "same_state": sum(states),
                "same_tokens": sum(exact),
                "protocol_errors": errors,
                "cosine_min_mean": [min(cosines), float(np.mean(cosines))],
                "audio_and_total_ms_p50_p95_p99": [
                    np.percentile(t, [50, 95, 99], axis=0).T.round(3).tolist() for t in times
                ],
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--profile", default="Q4_K_M")
    p.add_argument("--gpu-layers", type=int, default=100)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--tail", type=int, default=12)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--show-text", action="store_true")
    p.add_argument("audio", type=Path, nargs="+")
    args = p.parse_args()
    if args.repeat < 1 or args.tail < 0:
        p.error("Use positive repeats and a nonnegative tail")
    compare(args)

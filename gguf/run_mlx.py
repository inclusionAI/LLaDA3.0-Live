"""Replay a duplex conversation on Apple silicon with MLX and Metal."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hf/llada_live_thinker"))


class SpeechQueue:
    """Keep acknowledgements audible during delegation and discard pending audio on listen."""

    def __init__(self, factory):
        self.factory = factory
        self.queue = deque()

    def update(self, event):
        if event["state"] == "listen":
            self.queue.clear()
            return
        text = event["text"]
        end = event["turn_eos"] or (event["delegation_started"] and not event["protocol_errors"])
        if text and (not self.queue or self.queue[-1].end):
            self.queue.append(self.factory())
        if self.queue and not self.queue[-1].end:
            self.queue[-1].add(text, end)

    def packets(self, limit=None):
        while self.queue and self.queue[0].ready() and limit != 0:
            item = self.queue[0]
            packet = item.tick()
            if item.done:
                self.queue.popleft()
            if packet is not None:
                if packet.size != 1920 or not np.isfinite(packet).all():
                    raise RuntimeError("Invalid speech packet")
                yield packet
            if limit is not None:
                limit -= 1


def chunks(filename, tail):
    import soundfile as sf

    x, rate = sf.read(filename, dtype="float32", always_2d=True)
    x = x.mean(-1)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty, finite recording")
    if rate != 16000:
        from scipy.signal import resample_poly
        x = resample_poly(x, 16000, rate)
    return np.pad(x, (0, (-len(x)) % 6400 + tail * 6400)).reshape(-1, 6400)


def decisions(model, blocks, paced=False):
    start = time.perf_counter()
    for i, pcm in enumerate(blocks):
        due = start + i * .4
        if paced:
            time.sleep(max(0, due - time.perf_counter()))
        event = model.chunk(pcm)
        if paced:
            event["decision_lag_ms"] = round((time.perf_counter() - due) * 1000, 2)
        yield event


def replay(events, speech):
    for event in events:
        yield event
        if speech:
            speech.update(event)
            yield from speech.packets(5)
    if speech:
        yield from speech.packets()
        if speech.queue:
            raise RuntimeError("Unfinished speech turn. Increase --tail or supply more input.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--audio", required=True, type=Path)
    p.add_argument("--output", type=Path, help="Write speech packets to a 24 kHz WAV")
    p.add_argument("--talker-profile", choices=["Q4_0", "Q4_0_MTP", "Q8_0"], default="Q4_0")
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--voice-context", type=int, default=256)
    p.add_argument("--cache-mb", type=int, help="Optional MLX allocator cache limit in MiB")
    p.add_argument("--speaker", default="llada_female")
    p.add_argument("--language", default="chinese")
    p.add_argument("--tail", type=int, default=16)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--prompt")
    p.add_argument("--staged", action="store_true", help="Release Thinker before offline speech synthesis")
    p.add_argument("--paced", action="store_true", help="Replay at 400 ms intervals and report accumulated lag")
    args = p.parse_args()
    if args.tail < 0 or args.context < 1 or args.voice_context < 16 or (args.cache_mb or 0) < 0:
        p.error("Invalid context, tail or memory setting")
    if args.staged and (not args.output or args.paced):
        p.error("--staged requires --output and cannot be paced")
    if args.output and args.output.exists():
        p.error("Choose a new output WAV path")
    import mlx.core as mx
    if not mx.metal.is_available():
        p.error("The MLX runtime requires Metal on Apple silicon")
    if args.cache_mb is not None:
        mx.set_cache_limit(args.cache_mb * 1024**2)
    from mlx_live.think import Think

    blocks = chunks(args.audio, args.tail)
    thinker = Think(args.model_root / "thinker", args.cache, args.context)
    thinker.start(args.prompt)
    speech = sink = None
    source = decisions(thinker, blocks, args.paced)
    if args.staged:
        import gc
        events = []
        for event in source:
            print(json.dumps(event, ensure_ascii=False), flush=True)
            events.append(event)
        source = events
        del thinker
        gc.collect()
        mx.clear_cache()
    if args.output:
        import soundfile as sf
        from mlx_live.voice import Stream, Voice
        path = args.model_root / "talker" / f"talker-{args.talker_profile}.gguf"
        voice = Voice(path, args.voice_context, args.speaker, args.language)
        speech = SpeechQueue(lambda: Stream(voice, args.seed))
        sink = sf.SoundFile(args.output, "x", 24000, 1, format="WAV")
    try:
        for item in replay(source, speech):
            if isinstance(item, dict):
                if not args.staged:
                    print(json.dumps(item, ensure_ascii=False), flush=True)
            else:
                sink.write(item)
    finally:
        if sink:
            sink.close()


if __name__ == "__main__":
    main()

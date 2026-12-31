"""Short, offline duplex timing check. Never send probe audio to a client."""

from time import perf_counter

import numpy as np


def response(call, pcm, words):
    """Run one normal mixed prefill and commit a fixed five-token reply."""
    model, cache, protocol = call.model, call.cache, call.protocol
    ids, offset = protocol.chunk_ids(model.audio.seen == 0)
    reply = [protocol.ids["response"], *words, protocol.im_end]
    cache.generate(ids, offset, model.audio.encode(pcm), protocol.im_end, forced=reply)
    model.native.lib.live_sync(cache.handle)


def report(times):
    x = np.asarray(times)
    worst = x.sum(axis=1).max()
    return {
        "cycles": len(x),
        "budget_ms": 400,
        "status": "within_budget" if worst <= 400 else "over_budget",
        "thinker_ms_p50": round(float(np.median(x[:, 0])), 2),
        "five_packets_ms_p50": round(float(np.median(x[:, 1])), 2),
        "combined_ms_p50": round(float(np.median(x.sum(axis=1))), 2),
        "combined_ms_max": round(float(worst), 2),
        "cycles_over_budget": int((x.sum(axis=1) > 400).sum()),
    }


def self_check(model, voice):
    text = "现在我们开始进行语音测试，看看声音是否清晰。今天天气很好，一起去公园走走吧。"
    words = model.tokenizer.encode(text, add_special_tokens=False)[:5]
    rng = np.random.default_rng(43)
    times = []
    packets = voice.synthesize_stream([text], seed=43)
    try:
        # Leave space for all six cycles even at the minimum context.
        prompt = "Voice assistant." if model.context < 512 else None
        with model.new_duplex_session(system_prompt=prompt) as call:
            for i in range(6):
                pcm = rng.normal(0, 0.02, 6400).astype(np.float32)
                start = perf_counter()
                response(call, pcm, words)
                mid = perf_counter()
                for _ in range(5):
                    packet = next(packets, None)
                    if packet is None or packet.size != 1920 or not np.isfinite(packet).all():
                        raise RuntimeError("Startup check failed to produce 80 ms of finite audio")
                end = perf_counter()
                if i:
                    times.append(((mid - start) * 1000, (end - mid) * 1000))
                else:
                    warmup = (end - start) * 1000
    finally:
        packets.close()
        model.audio.reset()
        voice.engine.reset()
    return dict(warmup_ms=round(warmup, 2), **report(times))

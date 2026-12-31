"""Profile one-token AR steps with identical token inputs across separate runs."""

import argparse
import ctypes as C
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from native import GreedyCache, Model, PROFILES


def replay(model, args, prefix, inputs, detail=None):
    lib = model.lib
    trace = lib.live_trace_new(detail == "ops") if detail else None
    cache = None
    times, predictions, breakdown = [], [], {}
    try:
        cache = GreedyCache(model, len(prefix) + len(inputs) + 1, args.threads, prefix, trace=trace)
        lib.live_sync(cache.handle)
        step = lib.live_next
        for i, word in enumerate(inputs):
            ptr = word.ctypes.data
            if trace and i >= args.warmup:
                lib.live_trace_begin(trace)
            start = perf_counter_ns()
            token = step(cache.handle, ptr, None, 1, 0)
            elapsed = perf_counter_ns() - start
            if token < 0:
                raise RuntimeError(f"Decode failed at {i}")
            if i >= args.warmup:
                predictions.append(token)
                times.append(elapsed / 1e6)
        lib.live_sync(cache.handle)
        if trace:

            @C.CFUNCTYPE(None, C.c_char_p, C.c_int, C.c_double)
            def emit(name, calls, us):
                breakdown[name.decode()] = [calls / args.steps, round(us / args.steps, 3)]

            lib.live_trace_read(trace, emit)
    finally:
        if cache:
            cache.close()
        if trace:
            lib.live_trace_free(trace)
    return times, predictions, breakdown


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root", required=True, type=Path)
    p.add_argument("--profile", default="Q4_K_M", choices=["BF16", *PROFILES])
    p.add_argument("--device", default="auto")
    p.add_argument("--gpu-layers", type=int, default=100)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--prefix", type=int, default=256)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--warmup", type=int, default=16)
    p.add_argument("--trace", choices=["layers", "ops", "both", "none"], default="layers")
    args = p.parse_args()
    if min(args.steps, args.prefix, args.threads) < 1 or args.warmup < 0:
        p.error("Require positive steps, prefix, threads and nonnegative warmup")
    model = Model(
        args.model_root / f"LLaDA3.0-Live-Thinker-{args.profile}.gguf", args.gpu_layers, args.device
    )
    # Feed fixed IDs to keep input histories aligned despite different predictions.
    rng = np.random.default_rng(43)
    prefix = rng.integers(1, 100000, args.prefix, dtype=np.int32)
    inputs = rng.integers(1, 100000, (args.steps + args.warmup, 1), dtype=np.int32)
    times, ids, _ = replay(model, args, prefix, inputs)
    result = dict(
        ms_p50_p95_p99=np.percentile(times, [50, 95, 99]).round(4).tolist(),
        tokens_per_second=round(1000 / np.mean(times), 2),
        predictions=ids,
    )
    for detail in ("layers", "ops"):
        if args.trace not in ("both", detail):
            continue
        _, other, stats = replay(model, args, prefix, inputs, detail)
        if not stats:
            raise RuntimeError("No graph boundaries found. Check the pinned llama.cpp revision.")
        result[detail] = dict(
            matched=sum(x == y for x, y in zip(ids, other)),
            calls_and_sync_us_per_step=dict(sorted(stats.items(), key=lambda item: -item[1][1])),
        )
    print(json.dumps(result))


if __name__ == "__main__":
    main()

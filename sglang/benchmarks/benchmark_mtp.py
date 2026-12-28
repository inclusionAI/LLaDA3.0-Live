"""Time concurrent streaming MTP synthesis with a shared engine."""

import argparse
import concurrent.futures
import gc
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/talker"), str(ROOT / "src")]
from infer_reindex import LLaDA3LiveTalker, ReindexConfig  # noqa: E402

TEXT = (
    "清晨的第一缕阳光照进了窗子，小猫从沙发上跳下来，伸了一个懒腰。"
    "它走到院子里，看见树上有两只小鸟正在唱歌。"
    "远处的山坡上开满了五颜六色的花，微风吹过，空气中带着淡淡的清香。"
    "今天是星期天，我们准备沿着河边的小路，去公园散步。"
    "到了公园门口，我看见卖风筝的老爷爷，正把一只蓝色的蝴蝶放上天空。"
)


def measure(engine, n, limit, text, output):
    barrier = threading.Barrier(n)

    def call(i):
        stats = {}
        stream = engine.synthesize_stream(
            text, language="chinese", seed=43, stats_out=stats
        )
        frames, arrivals = [], []
        barrier.wait(timeout=30)
        start = time.perf_counter()
        try:
            for pcm in stream:
                arrivals.append((time.perf_counter() - start) * 1000)
                frames.append(pcm)
                if len(frames) == limit:
                    break
        finally:
            stream.close()
        end = time.perf_counter()
        data = np.concatenate(frames)
        if (
            data.size != 1920 * len(frames)
            or not np.isfinite(data).all()
            or np.max(np.abs(data)) < 0.01
        ):
            raise ValueError("Invalid or silent audio")
        if not limit and (
            not stats.get("eos")
            or stats.get("silence_early_stops")
            or stats.get("forced_chunk_advances")
        ):
            raise RuntimeError(f"Missing natural EOS: {stats}")
        if output:
            sf.write(output / f"b{n}-{i}.wav", data, 24000)
        # Do not let an arbitrarily long pre-rendered prefix hide later stalls.
        # A producer can only bank 400 ms of lead. Replay the measured service
        # intervals against a consumer that needs one frame every 80 ms.
        steps = np.diff(arrivals)
        drift = np.cumsum(np.r_[0.0, steps - 80])
        deficit = drift - np.minimum.accumulate(drift)
        return dict(
            frames=len(frames),
            first=arrivals[0],
            step=steps.tolist(),
            rtf=(end - start) / (0.08 * len(frames)),
            late=int((deficit > 400).sum()),
            required_lead_ms=float(deficit.max()),
            close_ms=(end - start) * 1000 - arrivals[-1],
            eos=stats.get("eos"),
            status=stats.get("status"),
        )

    with concurrent.futures.ThreadPoolExecutor(n) as pool:
        rows = list(pool.map(call, range(n)))
    first = [r["first"] for r in rows]
    steps = [t for r in rows for t in r.pop("step")]
    return dict(
        streams=n,
        frames=[r["frames"] for r in rows],
        first_ms=np.percentile(first, [50, 100]).tolist(),
        step_ms=np.percentile(steps, [50, 99, 100]).tolist(),
        rtf=max(r["rtf"] for r in rows),
        late=sum(r["late"] for r in rows),
        required_lead_ms=max(r["required_lead_ms"] for r in rows),
        rows=rows,
    )


def interrupt(engine):
    # Request cancellation while the next GPU frame is in flight. Discard it
    # before delivery, release the generator, then start a different sentence.
    entered, stop = threading.Event(), threading.Event()

    def speak():
        stream = engine.synthesize_stream(TEXT, language="chinese", seed=43)
        try:
            for i, pcm in enumerate(stream):
                if stop.is_set():
                    return
                if i == 10:
                    entered.set()
        finally:
            stream.close()

    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        task = pool.submit(speak)
        if not entered.wait(20):
            raise RuntimeError("No speech before cancellation")
        time.sleep(0.002)
        start = time.perf_counter()
        stop.set()
        task.result(timeout=10)
        closed = time.perf_counter()
        stream = engine.synthesize_stream(
            "好的，我先听你说。", language="chinese", seed=44
        )
        try:
            assert np.isfinite(next(stream)).all()
            return [(closed - start) * 1000, (time.perf_counter() - closed) * 1000]
        finally:
            stream.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["sglang", "torch"], required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--streams", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument(
        "--frames", type=int, default=0, help="Stop at this frame, or 0 for EOS"
    )
    p.add_argument("--text", default=TEXT)
    p.add_argument(
        "--repeat-text", type=int, default=1, help="Repeat the text in one utterance"
    )
    p.add_argument("--wait-ms", type=float, default=3)
    args = p.parse_args()
    if args.repeat_text < 1:
        p.error("--repeat-text must be positive")
    if args.backend == "torch" and max(args.streams) > 1:
        p.error("Use --streams 1 for the eager reference")
    if (
        min(args.streams) < 1
        or max(args.streams) > 8
        or args.frames < 0
        or args.frames == 1
    ):
        p.error("Use 1-8 streams and at least two frames")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cfg = ReindexConfig(enable_tn=False, reindex_stride=48, pin_first_frames=4)
    engine = LLaDA3LiveTalker(
        args.model, cfg, backend=args.backend, device="cuda"
    )
    adapters = {}
    if args.backend == "sglang":
        from duplex_live.mtp_sglang import attach_sglang

        adapters = attach_sglang(engine.rt, 8, args.wait_ms)
    try:
        engine.rt.prewarm(language="chinese")
        list(engine.synthesize_stream("你好，欢迎来到语音测试。", language="chinese"))
        for adapter in adapters.values():
            adapter.warm()
        if adapters:
            # Match the worker's post-warmup GC policy before timing any stream.
            gc.collect()
            gc.freeze()
        print("ready", flush=True)
        report = []
        text = args.text * args.repeat_text
        for n in args.streams:
            r = measure(engine, n, args.frames, text, args.output)
            report.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "rows"}), flush=True)
            (args.output / "report.json").write_text(json.dumps(report, indent=2))
        stops = [interrupt(engine) for _ in range(5)]
        (args.output / "cancel.json").write_text(json.dumps(stops))
        print("cancel and resume ms", np.median(stops, axis=0), flush=True)
    finally:
        for adapter in adapters.values():
            adapter.stop()


if __name__ == "__main__":
    main()

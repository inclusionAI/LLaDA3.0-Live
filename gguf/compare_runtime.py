"""Optional cross-engine checks. The reference side of this test needs PyTorch."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import reference
from hf_duplex import audio_chunks
from session import Thinker
from speech import Talker


def cosine(x, y):
    a, b = np.ravel(x).astype(np.float64), np.ravel(y).astype(np.float64)
    return float(a @ b / max(1e-20, np.linalg.norm(a) * np.linalg.norm(b)))


def percentiles(times):
    return np.round(np.percentile(times, [50, 95, 99]), 3).tolist()


def timed(fn, *args):
    start = perf_counter()
    value = fn(*args)
    return value, (perf_counter() - start) * 1000


@torch.inference_mode()
def compare_thinker(args):
    root = args.model_root
    native = Thinker(root, args.profile, args.device, args.gpu_layers, args.threads, context=args.context)
    ref = reference.Thinker(root, args.profile, args.torch_device, args.gpu_layers, args.threads)
    clips = [list(audio_chunks(path, args.tail)) for path in args.audio]
    scores, exact, counts = [], [], []
    times = {
        key: []
        for key in (
            "torch_audio",
            "ggml_audio",
            "old_ar",
            "new_ar",
            "old_reply_ar",
            "new_reply_ar",
            "old_total",
            "new_total",
            "old_decode",
            "new_decode",
        )
    }

    def replay(old, new, frames, r):
        old_prefill, next_token = old.cache.prefill, native.native.lib.live_next
        completed = {}

        def mark_old(*values):
            y = old_prefill(*values)
            completed["old"] = perf_counter()
            return y

        def mark_new(*values):
            y = next_token(*values)
            if values[2] is not None:
                completed["new"] = perf_counter()
            return y

        def old_reply(*values):
            result = old._generate(*values)
            # The last im_end in the legacy path otherwise completes asynchronously.
            old.model.native.lib.live_sync(old.cache.handle)
            completed["old"] = (perf_counter() - completed["old"]) * 1000
            return result

        def new_reply(*values):
            result = new.generate(*values)
            native.native.lib.live_sync(new.cache.handle)
            completed["new"] = (perf_counter() - completed["new"]) * 1000
            return result

        with (
            patch.object(old.cache, "prefill", mark_old),
            patch.object(native.native.lib, "live_next", mark_new),
        ):
            for i, x in enumerate(frames):
                ids, off = old.protocol.chunk_ids(i == 0)
                if new.protocol.chunk_ids(i == 0) != (ids, off):
                    raise ValueError("Protocol mismatch")

                def torch_encode(x):
                    return old._encode(x)[0].float().cpu().numpy()

                if r % 2:
                    a, ta = timed(torch_encode, x)
                    b, tb = timed(native.audio.encode, x)
                else:
                    b, tb = timed(native.audio.encode, x)
                    a, ta = timed(torch_encode, x)
                # Isolate AR with identical embeddings on both paths.
                v = torch.from_numpy(a)[None]
                if r % 2:
                    l, tl = timed(old_reply, ids, off, v)
                    m, tm = timed(new_reply, ids, off, a)
                else:
                    m, tm = timed(new_reply, ids, off, a)
                    l, tl = timed(old_reply, ids, off, v)
                l = l.sequences[0].tolist()
                if not r:
                    scores.append(cosine(a, b))
                    exact.append(l == m)
                    counts.append(len(l))
                if l != m or old.cache.length != new.cache.length:
                    raise AssertionError(f"AR mismatch at chunk {i}: {l}, {m}")
                if r:
                    for key, ms in [
                        ("torch_audio", ta),
                        ("ggml_audio", tb),
                        ("old_ar", tl),
                        ("new_ar", tm),
                        ("old_total", ta + tl),
                        ("new_total", tb + tm),
                    ]:
                        times[key].append(ms)
                    if len(l) > 2:
                        times["old_decode"].append(completed["old"])
                        times["new_decode"].append(completed["new"])
                        times["old_reply_ar"].append(tl)
                        times["new_reply_ar"].append(tm)

    for r in range(args.repeat + 1):
        for frames in clips:
            with ref.new_duplex_session(capacity=args.context) as old, native.new_duplex_session() as new:
                if old.prompt["text"] != new.prompt["text"]:
                    raise ValueError("Prompt mismatch")
                old.model.native.lib.live_sync(old.cache.handle)
                native.native.lib.live_sync(new.cache.handle)
                replay(old, new, frames, r)
    result = dict(
        chunks=len(scores),
        tokens=sum(counts),
        ar_matches=sum(exact),
        audio_cos_min_mean=[min(scores), np.mean(scores)],
        stage_ms={k: percentiles(v) for k, v in times.items() if v},
    )
    result["free_run"] = []
    for frames in clips:
        with ref.new_duplex_session(capacity=args.context) as old, native.new_duplex_session() as new:
            events = [[call.step(x) for x in frames] for call in [old, new]]
            result["free_run"].append(
                dict(
                    chunks=len(frames),
                    state_matches=sum(x["state"] == y["state"] for x, y in zip(*events)),
                    exact_chunks=sum(x["token_ids"] == y["token_ids"] for x, y in zip(*events)),
                    protocol_errors=[sum(bool(e["protocol_errors"]) for e in row) for row in events],
                    text=["".join(e["text"] for e in row) for row in events],
                    goals=[[d for e in row for d in e["delegations"]] for row in events],
                )
            )
    return result


def benchmark(voice, text):
    stamps, packets = [], []
    stats = {}
    start = perf_counter()
    for packet in voice.synthesize_stream([text], language="chinese", seed=43, stats_out=stats):
        stamps.append(perf_counter() - start)
        packets.append(packet.copy())
    total = perf_counter() - start
    if not stats["eos"] or len(packets) < 2 or not np.isfinite(packets).all():
        raise RuntimeError("Incomplete speech")
    return dict(
        frames=len(packets),
        first_ms=round(stamps[0] * 1000, 2),
        intervals_ms=percentiles(np.diff(stamps) * 1000),
        rtf=round(total / (len(stamps) * 0.08), 3),
    )


@torch.inference_mode()
def compare_voice(args):
    root = args.model_root
    if len(["".join(parts) for parts in Talker.segments([args.text])]) != 1:
        raise ValueError("Use a single short sentence for frame-aligned comparisons")
    ref = reference.load_talker(root, args.torch_device, args.talker_profile)
    live = Talker(root, args.device, args.threads, args.talker_profile)
    ref.prewarm()
    live.prewarm()
    stages = ref.rt.stages
    main, acoustic = stages["talker"], stages["acoustic"]
    records = []
    logits, heads = [], []
    projection = acoustic.module.linear

    def record_head(x, name, bias=False):
        y = projection(x, name, bias)
        if name.startswith("mtp.heads."):
            heads.append(y.detach().clone())
        return y

    def as_array(x):
        return x.flatten().float().cpu().numpy().copy()

    def observe_main(values):
        out = old_main(values)
        logits.append(as_array(out["logits0"]))
        return out

    def observe(values):
        out = old_acoustic(values)
        records.append(
            (
                as_array(values["hidden"]),
                int(values["codec0"].item()),
                as_array(values["sub_gumbel"]),
                as_array(out["full_codec"]).astype(np.int32),
                as_array(out["feedback"]),
                as_array(out["wav"]),
            )
        )
        return out

    old_main, old_acoustic = main.run, acoustic.run
    with (
        patch.object(main, "run", observe_main),
        patch.object(acoustic, "run", observe),
        patch.object(acoustic.module, "linear", record_head),
    ):
        benchmark(ref, args.text)
    prefix, feedback = live.prefix()
    ids = list(live.tokens([args.text])) + [live.cfg["tts_eos_token_id"]]
    hidden_cos, logit_cos, wave, matches = [], [], [], []
    for frame, (hidden, code, noise, codes, fb, wav) in enumerate(records):
        token = ids[frame] if frame < len(ids) else live.cfg["tts_pad_token_id"]
        h, l = live.main(token, feedback, prefix + frame)
        hidden_cos.append(cosine(h, hidden))
        logit_cos.append(cosine(l, logits[frame]))
        predicted, _ = live.mtp(hidden, code, prefix + frame, noise)
        matches.append(predicted[1:] == codes[1:])
        wave.append((wav, live.decode(codes, frame)))
        feedback = fb
    a, b = np.stack(wave, axis=1)
    result = dict(
        frames=len(records),
        mean_hidden_cos=np.mean(hidden_cos),
        mean_logits_cos=np.mean(logit_cos),
        matched_residual_codes=int(np.sum(matches)),
        residual_codes=len(matches) * 15,
        waveform_cos=cosine(a, b),
        waveform_rmse=float(np.sqrt(np.mean((a - b) ** 2))),
    )
    benchmark(live, args.text)
    for i in range(args.repeat):
        for name, voice in [("ggml", live), ("torch", ref)] if i % 2 else [("torch", ref), ("ggml", live)]:
            result.setdefault(name, []).append(benchmark(voice, args.text))
    # Replace only this benchmark instance's MTP graph with a teacher-forced
    # graph after all serving-path measurements have finished.
    from speech import mask

    engine = live.engine
    engine.check(engine.lib.speech_build(engine.handle, b"audit", live.capacity))
    engine.reset()
    tc = ref.rt
    header = tc.conditioning["header_llada_female_chinese"]
    cache = [torch.zeros(1, 8, 1, 128, device=tc.device) for _ in range(56)]
    initial, _, _ = tc._talker(header, 0, cache)
    output = {f"logits{i}": np.empty(2048, np.float32) for i in range(15)}

    def forced(pos, hidden, codes, enabled):
        return engine.run(
            "mtp",
            output,
            hidden=hidden,
            code=codes[0],
            pos=pos,
            mask=mask(live.capacity, pos),
            enabled=enabled,
            targets=codes[1:],
        )

    for pos, vector in enumerate(initial[0]):
        forced(pos, as_array(vector), np.zeros(16, np.int32), 0)
    cos, exact = [], []
    for i, (hidden, _, _, codes, _, _) in enumerate(records):
        for j, y in enumerate(forced(prefix + i, hidden, codes, 1)):
            target = as_array(heads[15 * i + j])
            cos.append(cosine(y, target))
            exact.append(int(y.argmax() == target.argmax()))
    result.update(mtp_logit_cos_min_mean=[min(cos), np.mean(cos)], mtp_top1=sum(exact))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root", required=True, type=Path)
    p.add_argument("--profile", default="Q4_K_M")
    p.add_argument("--talker-profile", default="Q4_0")
    p.add_argument("--device", default="CUDA0", choices=["CUDA0", "cpu"])
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--tail", type=int, default=12)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--text", help="Short single-segment Chinese reference utterance")
    p.add_argument("audio", type=Path, nargs="*")
    args = p.parse_args()
    if args.repeat < 1 or not (args.text or args.audio):
        p.error("Provide audio or --text and a positive repeat count")
    args.torch_device = "cuda" if args.device == "CUDA0" else "cpu"
    args.gpu_layers = 100 if args.device == "CUDA0" else 0
    torch.set_num_threads(args.threads)
    if args.audio:
        print(json.dumps(compare_thinker(args), ensure_ascii=False), flush=True)
    if args.text:
        print(json.dumps(compare_voice(args), ensure_ascii=False), flush=True)

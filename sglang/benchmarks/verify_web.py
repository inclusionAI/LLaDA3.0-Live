"""Live web audio flow, optionally interrupting with playback ACK withheld."""

import asyncio
import json
import os
import time
from math import gcd
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from websockets.asyncio.client import connect


async def main(index=0):
    base = os.environ.get("DUPLEX_WEB_TEST_URL", "http://127.0.0.1:18884").rstrip("/")
    public = urlsplit(
        os.environ.get("DUPLEX_UI_PUBLIC_BASE", "http://localhost:18884/")
    )
    prefix = public.path.rstrip("/")
    source = Path(
        os.getenv(f"DUPLEX_WEB_TEST_SOURCE_{index}")
        or os.getenv("DUPLEX_SAMPLE_AUDIO", "")
    )
    if not source.is_file():
        raise SystemExit("Set DUPLEX_SAMPLE_AUDIO to a local WAV file")
    audio, sr = sf.read(source, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        g = gcd(sr, 16000)
        audio = resample_poly(audio, 16000 // g, sr // g).astype("float32")
    chunks = []
    packets = 0
    epoch = 0
    lead = 0.0
    max_lead = 0.0
    interrupt_at = None
    interrupt_ms = None
    interrupt_mode = os.environ.get("DUPLEX_WEB_TEST_INTERRUPT", "1")
    test_interrupt = interrupt_mode != "0"
    voice_interrupt = interrupt_mode == "voice"
    voice_start_seq = None
    voice_submitted = False
    speech_starts, first_packets = {}, {}
    voice_audio = None
    if voice_interrupt:
        voice_audio, voice_sr = sf.read(
            os.environ["DUPLEX_WEB_TEST_INTERRUPT_SOURCE"], dtype="float32"
        )
        if voice_audio.ndim > 1:
            voice_audio = voice_audio.mean(axis=1)
        if voice_sr != 16000:
            g = gcd(voice_sr, 16000)
            voice_audio = resample_poly(voice_audio, 16000 // g, voice_sr // g).astype(
                "float32"
            )
    ack_after_interrupt = not test_interrupt or voice_interrupt
    first_audio = asyncio.Event()
    cancelled = asyncio.Event()
    backend = Path("config/responses_backend.json")
    if not backend.exists():
        backend = Path("config/responses_backend.example.json")
    async with httpx.AsyncClient(base_url=base) as c:
        r = await c.get(prefix + "/api/status")
        r.raise_for_status()
        runtime = {"torch": "PyTorch", "sglang": "SGLang"}[
            os.getenv("DUPLEX_MTP_RUNTIME", "sglang")
        ]
        assert r.json()["ready"] and runtime in r.json()["tts"]
    async with connect(
        base.replace("http", "ws", 1) + prefix + "/api/conversation",
        origin=f"{public.scheme}://{public.netloc}",
        max_size=1000000,
    ) as ws:
        connect_started = time.perf_counter()
        await ws.send(
            json.dumps(
                {
                    "type": "start",
                    "delegation_mode": "preview",
                    "chunk_ms": 400,
                    "backend_model": os.environ.get("DUPLEX_BACKEND_MODEL")
                    or json.loads(backend.read_text())["model"],
                }
            )
        )
        ready = json.loads(await ws.recv())
        assert ready["type"] == "ready", ready
        connect_ready_ms = (time.perf_counter() - connect_started) * 1000

        async def receive():
            nonlocal packets, epoch, lead, max_lead, interrupt_ms
            async for raw in ws:
                e = json.loads(raw)
                assert e["type"] not in {"error", "notice"}, e
                if e["type"] == "chunk":
                    chunks.append(e)
                elif e["type"] == "speech_started":
                    speech_starts[e["speech_id"]] = time.perf_counter()
                elif e["type"] == "cancel_audio":
                    epoch = max(epoch, e["epoch"])
                    lead = 0.0
                    if (
                        interrupt_at is not None
                        and not cancelled.is_set()
                        and (
                            not voice_interrupt
                            or (voice_submitted and e.get("reason") == "model_listen")
                        )
                    ):
                        interrupt_ms = (time.perf_counter() - interrupt_at) * 1000
                        cancelled.set()
                elif e["type"] == "audio_packet" and e["packet"]["type"] == "audio":
                    p = e["packet"]
                    if p["epoch"] < epoch:
                        continue
                    if p["speech_id"] not in first_packets:
                        began = speech_starts.get(p["speech_id"])
                        first_packets[p["speech_id"]] = (
                            (time.perf_counter() - began) * 1000
                            if began is not None
                            else None
                        )
                    packets += 1
                    first_audio.set()
                    if ack_after_interrupt:
                        # Drain after the cancellation check. This test does not
                        # claim physical playback; DOM checks cover AudioContext ACKs.
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "playback",
                                    "speech_id": p["speech_id"],
                                    "epoch": p["epoch"],
                                    "played_samples": p["audio_samples_end"],
                                }
                            )
                        )
                    else:
                        lead += p["samples"] / p["sample_rate"]
                        max_lead = max(max_lead, lead)
                        assert lead <= ready["playback_lead_ms"] / 1000 + 1e-6, lead

        async def controls():
            nonlocal interrupt_at, ack_after_interrupt
            await asyncio.wait_for(first_audio.wait(), 30)
            if not test_interrupt:
                return
            await asyncio.sleep(
                0.7
            )  # Let the delivery window block without playback ACK.
            interrupt_at = time.perf_counter()
            if not voice_interrupt:
                await ws.send(json.dumps({"type": "interrupt"}))
            await asyncio.wait_for(cancelled.wait(), 8 if voice_interrupt else 2)
            ack_after_interrupt = True

        receiver = asyncio.create_task(receive())
        controller = asyncio.create_task(controls())
        try:
            start = time.perf_counter()
            count = int(os.environ.get("DUPLEX_WEB_TEST_CHUNKS", "60"))
            for seq in range(count):
                await asyncio.sleep(max(0, start + seq * 0.4 - time.perf_counter()))
                if receiver.done():
                    receiver.result()
                if controller.done():
                    controller.result()
                if voice_interrupt and interrupt_at is not None:
                    if voice_start_seq is None:
                        voice_start_seq = seq
                        voice_submitted = True
                        interrupt_at = time.perf_counter()
                    offset = seq - voice_start_seq
                    a = voice_audio[offset * 6400 : (offset + 1) * 6400]
                else:
                    a = audio[seq * 6400 : (seq + 1) * 6400]
                a = np.pad(a, (0, 6400 - len(a))).astype("<f4")
                await ws.send(a.tobytes())
            await controller
            await asyncio.sleep(1)
            assert len(chunks) == count and packets > 0
            if test_interrupt:
                assert interrupt_ms < (8000 if voice_interrupt else 400), interrupt_ms
            await ws.send(json.dumps({"type": "stop"}))
            await receiver
        finally:
            for t in [receiver, controller]:
                t.cancel()
            await asyncio.gather(receiver, controller, return_exceptions=True)
    result = {
        "chunks": len(chunks),
        "connect_ready_ms": connect_ready_ms,
        "system_prefill_ms": ready.get("system_prefill_ms"),
        "first_two_chunk_ms": [row["latency_ms"] for row in chunks[:2]],
        "audio_packets": packets,
        "speech_to_first_packet_ms": first_packets,
        "voice_start_seq": voice_start_seq,
        "max_unacked_seconds": max_lead,
        "interrupt_to_cancel_ms": interrupt_ms,
        "interrupt_tested": test_interrupt,
        "interrupt_mode": (
            "voice" if voice_interrupt else "manual" if test_interrupt else "none"
        ),
        "input_continued_after_interrupt": test_interrupt,
        "physical_speaker_verified": False,
        "deadline_misses": sum(row["latency_ms"] > 400 for row in chunks),
        "chunk_latency_ms": {
            "mean": float(np.mean([row["latency_ms"] for row in chunks])),
            "p50": float(np.median([row["latency_ms"] for row in chunks])),
            "p90": float(np.percentile([row["latency_ms"] for row in chunks], 90)),
            "p99": float(np.percentile([row["latency_ms"] for row in chunks], 99)),
            "maximum": max(row["latency_ms"] for row in chunks),
        },
    }
    async with httpx.AsyncClient(
        base_url=os.environ.get("DUPLEX_NATIVE_URL", "http://127.0.0.1:18892"),
        trust_env=False,
    ) as native:
        r = await native.get(
            f"/sessions/{ready['session_id']}/events", params={"follow": "false"}
        )
        r.raise_for_status()
        own_events = [json.loads(line) for line in r.text.splitlines() if line]
        own_chunks = [e for e in own_events if e["kind"] == "chunk_result"]
        assert len(own_chunks) == len(chunks)
        for client, native_chunk in zip(chunks, own_chunks):
            assert (
                client.get("raw") == native_chunk["raw"]
            ), "Thinker raw output changed in transit"
            assert client.get("attributes") == native_chunk.get("attributes", [])
            assert client.get("delegations") == [
                d["content"]
                for d in native_chunk.get("delegations", [])
                if d.get("content")
            ]
        result["thinker_raw_verified"] = True
        result["playback_cancels"] = [
            e for e in own_events if e["kind"] == "playback_cancel"
        ]
        result["delegations"] = [
            d for e in own_chunks for d in e.get("delegations", [])
        ]
        result["phase_ms"] = {}
        for name in ["prepare", "audio_encoder", "prefill", "decode", "total"]:
            samples = [e["timing_ms"][name] for e in own_chunks]
            if any(value is None for value in samples):
                result["phase_ms"][name] = {"available": False}
                continue
            values = np.asarray(samples)
            result["phase_ms"][name] = dict(
                mean=float(np.mean(values)),
                p50=float(np.median(values)),
                p99=float(np.percentile(values, 99)),
                maximum=float(np.max(values)),
            )
        result["protocol_violations"] = [
            dict(audio_seq=e["audio_seq"], errors=e["protocol_errors"])
            for e in own_chunks
            if e.get("protocol_errors")
        ]
        health = (await native.get("/health")).json()
        if health.get("audio_context_mode") in {"raw_waveform_left8", "cnn_left8"}:
            contexts = [e["audio_context"] for e in own_chunks]
            assert len(contexts) == count
            for seq, context in enumerate(contexts):
                assert context["current_chunk"] == seq
                assert context["visible_chunks"] == min(seq + 1, 9)
                assert context["first_visible_chunk"] == max(0, seq - 8)
                assert context["emitted_tokens"] == 5
            result["audio_context"] = contexts
        result["frontend_health"] = {
            k: health[k]
            for k in [
                "backend",
                "checkpoint",
                "model",
                "context_tokens",
                "kv_pool_tokens",
                "automatic_delegation",
                "delegation_format",
                "audio_context_mode",
            ]
        }
        for key in (
            "graph_execution_counts",
            "speculative_algorithm",
            "inference_policy",
            "speech_decoding",
        ):
            if key in health:
                result["frontend_health"][key] = health[key]
        expected = os.getenv("DUPLEX_CLOVER_SAMPLING")
        if expected and os.getenv("DUPLEX_LLADA_LIVE_ENGINE") in ("sglang", "clover"):
            legacy = os.getenv("DUPLEX_LLADA_LIVE_ENGINE") == "clover"
            mode = os.getenv("DUPLEX_CLOVER_MODE", "self-spec" if legacy else "ar")
            algorithm = "CLOVER" if mode == "self-spec" else None
            assert health["speculative_algorithm"] == algorithm
            assert health["inference_policy"] == expected, health["inference_policy"]
        result["tts_graphs"] = health["tts"]["engine"]["decode_cuda_graph"]
    result["session_id"] = ready["session_id"]
    target = (
        f"results/mtp_web_validation_{index}.json"
        if int(os.environ.get("DUPLEX_WEB_TEST_SESSIONS", "1")) > 1
        else "results/mtp_web_validation.json"
    )
    Path(target).write_text(json.dumps(result, indent=2))
    print("MTP_WEB_PASS", json.dumps(result), flush=True)
    return result


async def run():
    count = int(os.environ.get("DUPLEX_WEB_TEST_SESSIONS", "1"))
    results = await asyncio.gather(*(main(i) for i in range(count)))
    if os.environ.get("DUPLEX_WEB_REQUIRE_REALTIME") == "1":
        assert all(r["deadline_misses"] == 0 for r in results), results
    if count > 1:
        Path("results/mtp_web_multisession.json").write_text(
            json.dumps(results, indent=2)
        )
        print("MULTISESSION_PASS", count, flush=True)


asyncio.run(run())

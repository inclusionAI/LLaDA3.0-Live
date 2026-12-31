"""Replay a spoken question against the local Web demo at real-time pace."""

import argparse
import asyncio
import base64
import json
import time
from contextlib import suppress
from pathlib import Path

import numpy as np
from run import audio_chunks
from websockets.asyncio.client import connect


async def check(args):
    frames = list(audio_chunks(args.audio, 40))
    host = f"127.0.0.1:{args.port}"
    async with connect(f"ws://{host}/api/conversation", origin=f"http://{host}", proxy=None) as ws:

        async def send(kind, **values):
            await ws.send(json.dumps(dict(type=kind, **values)))

        async def stream():
            start = time.monotonic()
            for i, pcm in enumerate(frames):
                await asyncio.sleep(max(0, start + i * 0.4 - time.monotonic()))
                sent.append(time.monotonic())
                await ws.send(pcm.astype("<f4", copy=False).tobytes())

        async def play():
            while True:
                packet = await playback.get()
                await asyncio.sleep(0.08)
                await send(
                    "playback",
                    speech_id=packet["speech_id"],
                    epoch=packet["epoch"],
                    played_samples=packet["audio_samples_end"],
                )

        sent = []
        playback = asyncio.Queue()
        first_ms = cancel_ms = cancel_start = None
        start_call = time.monotonic()
        await send("start", chunk_ms=400, delegation_mode="preview", silence_gate=False)
        ready = json.loads(await asyncio.wait_for(ws.recv(), 60))
        if ready["type"] != "ready" or ready["playback_lead_ms"] != 400:
            raise RuntimeError(ready)
        ready_ms = (time.monotonic() - start_call) * 1000
        tasks = [asyncio.create_task(stream()), asyncio.create_task(play())]
        chunks, words, goals = [], [], []
        packets = 0
        peak = 0.0
        cancelled = False
        speech_done = False
        try:
            async with asyncio.timeout(len(frames) * 0.4 + 30):
                while True:
                    event = json.loads(await ws.recv())
                    kind = event["type"]
                    if kind == "error":
                        raise RuntimeError(event)
                    if kind == "chunk":
                        chunks.append(event["latency_ms"])
                        # All three gateways expose completed preview instructions here.
                        # A separate task event may describe the same request.
                        goals.extend(goal for goal in event.get("delegations", []) if goal)
                    if kind == "text":
                        words.append(event["text"])
                    if kind == "cancel_audio" and event["reason"] == "manual":
                        cancelled = True
                        cancel_ms = (time.monotonic() - cancel_start) * 1000
                        break
                    if kind == "audio_packet":
                        packet = event["packet"]
                        if packet["type"] == "done":
                            speech_done = True
                        if packet["type"] == "audio":
                            x = np.frombuffer(base64.b64decode(packet["pcm_f32_base64"]), "<f4")
                            if len(x) != 1920 or not np.isfinite(x).all():
                                raise ValueError("Invalid PCM packet")
                            if packets == 0:
                                first_ms = (time.monotonic() - sent[packet["source_audio_seq"]]) * 1000
                            packets += 1
                            peak = max(peak, float(np.abs(x).max()))
                            if args.interrupt and packets == 3:
                                cancel_start = time.monotonic()
                                await send("interrupt")
                            playback.put_nowait(packet)
                    if speech_done and (not args.delegation or goals):
                        break
        finally:
            for task in tasks:
                task.cancel()
            for task in tasks:
                with suppress(asyncio.CancelledError):
                    await task
            await send("stop")
        text = "".join(words)
        if not chunks or not peak or cancelled != args.interrupt or (args.delegation and not goals):
            raise RuntimeError("Missing audio, cancellation or expected delegation event")
        if "<delegation>" in text or "</delegation>" in text or any(goal in text for goal in goals):
            raise RuntimeError("Delegation leaked into spoken text")
        print(
            json.dumps(
                {
                    "chunks": len(chunks),
                    "max_step_ms": max(chunks),
                    "step_p50_ms": float(np.median(chunks)),
                    "ready_ms": ready_ms,
                    "source_to_first_ms": first_ms,
                    "cancel_ms": cancel_ms,
                    "packets": packets,
                    "cancelled": cancelled,
                    "text": text,
                    "goals": goals,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--port", type=int, default=18884)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--interrupt", action="store_true")
    mode.add_argument("--delegation", action="store_true")
    asyncio.run(check(ap.parse_args()))

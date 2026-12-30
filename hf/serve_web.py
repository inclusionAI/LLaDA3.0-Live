"""Single-GPU, single-caller HF demo. Serve only on loopback."""

import argparse
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import queue
import re
import sys
import time
from urllib.parse import urlsplit
import uuid

import numpy as np
from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response

from hf_duplex import (
    SAMPLES,
    add_backend_options,
    check_backend_options,
    load_talker,
    load_thinker,
    load_tokenizer,
    timed_step,
)
from llada_live_tts.instruct import select_instruct

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web import WEB, call_error
from web.audio_input import AdaptiveSilenceGate, SILENCE_DB_RANGE, silence_settings
from web.playback import PlaybackWindow


def settings(msg):
    return silence_settings(
        msg.get("silence_gate", True),
        msg.get("silence_threshold_db", -60),
        msg.get("silence_auto", True),
        msg.get("silence_auto_min_db", -30),
    )


class Conversation:
    """Keep control messages responsive while either model is working."""

    def __init__(self, ws, tokenizer, talker):
        self.ws = ws
        self.tokenizer = tokenizer
        self.talker = talker
        self.playback = PlaybackWindow()
        self.audio = asyncio.Queue(maxsize=8)
        self.turns = asyncio.Queue(maxsize=8)
        self.fragments = None
        self.pending = []
        self.attributes = []
        self.muted_turn = False
        self.listening = False

    async def send(self, kind, **fields):
        await self.ws.send(json.dumps(dict(type=kind, **fields), ensure_ascii=False))

    def finish(self):
        if self.fragments is not None:
            self.fragments.put_nowait(None)
            self.fragments = None
        self.pending.clear()
        self.attributes.clear()

    async def interrupt(self, reason):
        self.finish()
        self.muted_turn = reason == "manual"
        await self.playback.cancel(self.playback.epoch + 1)
        await self.send("cancel_audio", epoch=self.playback.epoch, reason=reason)

    async def receive(self, gate):
        seq = 0
        async for data in self.ws:
            if isinstance(data, bytes):
                if data == b"\0":
                    data = bytes(4 * SAMPLES)
                if len(data) != 4 * SAMPLES:
                    raise ValueError("Expected one 400 ms PCM frame")
                samples = np.frombuffer(data, dtype="<f4")
                if not np.isfinite(samples).all():
                    raise ValueError("Invalid samples")
                wave, stats = gate.process(samples)
                self.audio.put_nowait((seq, time.monotonic(), wave))
                await self.send("accepted", seq=seq, **stats)
                seq += 1
                continue
            msg = json.loads(data)
            kind = msg["type"]
            if kind == "stop":
                return
            if kind == "interrupt":
                await self.interrupt("manual")
            elif kind == "playback":
                await self.playback.acknowledge(
                    msg["speech_id"], msg["epoch"], msg["played_samples"]
                )
            elif kind == "input_settings":
                gate.configure(settings(msg))
                await self.send("input_settings", settings=gate.snapshot())
            elif kind != "ping":
                raise ValueError("Unsupported control")

    async def think(self, call, executor):
        while True:
            seq, arrival, wave = await self.audio.get()
            queued = (time.monotonic() - arrival) * 1000
            event = await asyncio.get_running_loop().run_in_executor(
                executor, timed_step, call, wave
            )
            state, end = event["state"], event["turn_eos"]
            goals = [task["content"] for task in event["delegations"]]
            await self.send(
                "chunk",
                seq=seq,
                state=state,
                raw=event["raw"],
                attributes=event["attributes"],
                delegations=goals,
                turn_eos=end,
                latency_ms=queued + event["step_ms"],
                queue_ms=queued,
            )
            for goal in goals if self.delegation == "preview" else ():
                await self.send(
                    "task",
                    task=dict(task_id=uuid.uuid4().hex, status="preview", goal=goal),
                )
            if state == "listen" and not self.listening:
                await self.interrupt("model_listen")
            self.listening = state == "listen"
            if state in ("response", "backchannel") and not self.muted_turn:
                self.attributes.extend(event["attributes"])
                self.pending.extend(event["text_token_ids"])
                # Only parser-approved speech reaches TTS. A UTF-8 character
                # can straddle two Thinker steps.
                text = self.tokenizer.decode(self.pending, skip_special_tokens=False)
                if text and not text.endswith("\ufffd"):
                    self.pending.clear()
                    if self.fragments is None and text.strip():
                        lang = (
                            "chinese"
                            if re.search(r"[\u3400-\u9fff]", text)
                            else "english"
                        )
                        self.fragments = queue.SimpleQueue()
                        self.turns.put_nowait(
                            (
                                self.playback.epoch,
                                seq,
                                self.fragments,
                                lang,
                                select_instruct(self.attributes),
                            )
                        )
                    if self.fragments is not None:
                        self.fragments.put_nowait(text)
                        await self.send(
                            "text", text=text, audio_seq=seq, state=state, turn_eos=end
                        )
            if end or event["delegation_started"] or state in ("listen", "silence"):
                self.finish()
                self.muted_turn = False

    async def speak(self, executor):
        loop = asyncio.get_running_loop()
        while True:
            epoch, seq, fragments, lang, instruct = await self.turns.get()
            if epoch != self.playback.epoch:
                continue
            sid = uuid.uuid4().hex
            await self.send("speech_started", speech_id=sid, epoch=epoch)
            stream = self.talker.synthesize_stream(
                iter(fragments.get, None), language=lang, instruct=instruct
            )
            total = 0
            try:
                while epoch == self.playback.epoch:
                    pcm = await loop.run_in_executor(executor, next, stream, None)
                    if pcm is None:
                        break
                    total += pcm.size
                    packet = dict(
                        type="audio",
                        speech_id=sid,
                        epoch=epoch,
                        sample_rate=24000,
                        samples=pcm.size,
                        audio_samples_end=total,
                        source_audio_seq=seq,
                    )
                    if not await self.playback.admit(packet):
                        break
                    packet["pcm_f32_base64"] = base64.b64encode(
                        pcm.astype("<f4", copy=False)
                    ).decode()
                    await self.send("audio_packet", packet=packet)
            finally:
                await loop.run_in_executor(executor, stream.close)
            if epoch == self.playback.epoch:
                await self.send(
                    "audio_packet", packet=dict(type="done", epoch=epoch, speech_id=sid)
                )
                await self.send("speech_finished", speech_id=sid, epoch=epoch)

    async def run(self, model, options):
        start = json.loads(await asyncio.wait_for(self.ws.recv(), 10))
        self.delegation = start.get("delegation_mode", "preview")
        if (
            start["type"] != "start"
            or start.get("chunk_ms") != 400
            or self.delegation not in ("preview", "disabled")
        ):
            raise ValueError("Expected a 400 ms preview call")
        gate = AdaptiveSilenceGate(settings(start))
        prompt = start.get("system_prompt") or None

        def open_call():
            return model.new_duplex_session(
                self.tokenizer, system_prompt=prompt, **options
            )

        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(1) as thinker, ThreadPoolExecutor(1) as speaker:
            before = time.monotonic()
            with await loop.run_in_executor(thinker, open_call) as call:
                await self.send(
                    "ready",
                    session_id=uuid.uuid4().hex,
                    chunk_ms=400,
                    sample_rate=16000,
                    recording_mode="local",
                    delegation_mode=self.delegation,
                    preview_only=self.delegation == "preview",
                    playback_lead_ms=400,
                    input_settings=gate.snapshot(),
                    system_prefill_ms=(time.monotonic() - before) * 1000,
                    system_prompt=dict(
                        call.prompt, source="custom" if prompt else "default"
                    ),
                )
                tasks = [
                    asyncio.create_task(c)
                    for c in (
                        self.receive(gate),
                        self.think(call, thinker),
                        self.speak(speaker),
                    )
                ]
                try:
                    done, _ = await asyncio.wait(
                        tasks, return_when=asyncio.FIRST_COMPLETED
                    )
                    for task in done:
                        task.result()
                finally:
                    # Release a decoder waiting on its next fragment before joining workers.
                    self.finish()
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    await loop.run_in_executor(thinker, lambda: None)


async def main(args):
    path = args.model_root / "thinker"
    tokenizer = load_tokenizer(path)
    model = load_thinker(path, args)
    talker = load_talker(args.model_root / "talker", args)
    talker.prewarm()
    cfg = json.loads((path / "config.json").read_text())["duplex"]
    default = cfg["system_prompt"]
    status = dict(
        frontend="LLaDA3 Live · HF",
        tts="LLaDA-Live Talker (MTP) · " + {"torch": "PyTorch", "mlx": "MLX"}[args.backend],
        chunk_ms=[400],
        playback_lead_ms=400,
        worker_ready=False,
        automatic_delegation=False,
        backend_models=[],
        default_model=None,
        silence_gate_default=True,
        silence_threshold_range_db=SILENCE_DB_RANGE,
        input_settings_default=AdaptiveSilenceGate(settings({})).snapshot(),
        recording_mode="local",
        sample_available=args.sample is not None,
        supports_custom_system_prompt=True,
        default_system_prompt=dict(text=default),
        system_prompt_presets={
            "delegate": default,
            **cfg.get("additional_system_prompts", {}),
        },
    )
    assets = {"/": ("text/html", (WEB / "index.html").read_bytes())}
    for name in ("call.css", "call.js", "audio-worklet.js", "i18n.js"):
        mime = "text/css" if name.endswith(".css") else "text/javascript"
        assets["/static/" + name] = (mime, (WEB / "static" / name).read_bytes())
    if args.sample:
        assets["/api/sample"] = ("audio/wav", args.sample.read_bytes())
    busy = False
    hosts = {f"{name}:{args.port}" for name in ("localhost", "127.0.0.1")}

    def request(ws, req):
        route = urlsplit(req.path).path
        host = req.headers.get("Host")
        if host not in hosts:
            return ws.respond(403, "Unknown host")
        if route == "/api/conversation":
            if req.headers.get("Origin") != "http://" + host:
                return ws.respond(403, "Unknown origin")
            return None
        if route == "/api/status":
            mime, data = (
                "application/json",
                json.dumps(dict(status, ready=not busy)).encode(),
            )
        elif route in assets:
            mime, data = assets[route]
        else:
            return ws.respond(404, "Not found")
        headers = Headers(
            {
                "Content-Type": mime,
                "Content-Length": str(len(data)),
                "Connection": "close",
                "Cache-Control": "no-store",
            }
        )
        return Response(200, "OK", headers, data)

    async def handler(ws):
        nonlocal busy
        if busy:
            await ws.send(json.dumps(dict(type="error", message="另一路通话正在进行")))
            return
        busy = True
        session = Conversation(ws, tokenizer, talker)
        try:
            await session.run(
                model, dict(mode=args.mode, sampling=args.sampling, capacity=args.capacity)
            )
        except ConnectionClosed:
            pass
        except Exception as error:
            logging.exception("Call failed")
            if ws.close_code is None:
                await session.send(
                    "error", message=call_error(error, "通话失败，请查看服务日志。")
                )
        finally:
            busy = False

    async with serve(
        handler, "127.0.0.1", args.port, process_request=request, max_size=131072
    ):
        print(f"Open http://127.0.0.1:{args.port}/", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument(
        "--sample", type=Path, help="Optional public WAV for replay and echo testing"
    )
    parser.add_argument("--port", type=int, default=18884)
    parser.add_argument("--mode", choices=("ar", "self_spec"), default="ar")
    parser.add_argument("--sampling", choices=("greedy", "rejection"), default="greedy")
    parser.add_argument("--capacity", type=int, default=32768, help="Context tokens per call")
    add_backend_options(parser)
    args = parser.parse_args()
    if args.sampling == "rejection" and args.mode != "self_spec":
        parser.error("Use --mode self_spec for rejection sampling")
    check_backend_options(parser, args)
    asyncio.run(main(args))

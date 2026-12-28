"""One Live connection, independent microphone, playback and decision consumers."""

import array
import asyncio
import base64
import json
import sys
import wave
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp

SAMPLES = 6400
BLOCK = SAMPLES * 4


def start_message(web, prompt):
    msg = dict(type="start")
    if prompt is not None:
        msg["system_prompt"] = prompt
    if web:
        msg.update(chunk_ms=400, delegation_mode="preview", input_mode="mic",
                   capture_rate=16000, catch_up=False, silence_auto=True,
                   silence_gate=True, silence_auto_min_db=-42)
    return msg


def check_ready(msg, web):
    if msg.get("type") != "ready" or msg.get("chunk_ms") != 400 or msg.get("sample_rate") != 16000:
        raise RuntimeError("Live must acknowledge 400 ms blocks at 16 kHz.")
    # Older HF gateways advertise preview via delegation_mode alone.
    mode = msg.get("delegation_mode")
    if web and (msg.get("preview_only", mode == "preview") is not True or mode not in (None, "preview")):
        raise RuntimeError("Live gateway did not confirm preview mode. No audio sent.")


async def microphone():
    import sounddevice as sd

    # No callback blocks on socket I/O. Stop on overflow instead of silently
    # replaying a stale stream of commands after the network recovers.
    loop = asyncio.get_running_loop()
    q = asyncio.Queue(6)
    overrun = asyncio.Event()

    def put(block, failed):
        if failed or q.full() or len(block) != BLOCK:
            overrun.set()
        else:
            q.put_nowait(block)

    def callback(data, frames, timing, status):
        loop.call_soon_threadsafe(put, bytes(data), bool(status))

    with sd.RawInputStream(samplerate=16000, blocksize=SAMPLES, channels=1,
                           dtype="float32", callback=callback):
        print("Listening. Speak your task. Press Esc or Ctrl+C to end.", flush=True)
        while True:
            block = await asyncio.wait_for(q.get(), 5)
            if overrun.is_set():
                raise RuntimeError("Microphone overflow. Start a fresh session.")
            yield block


async def recording(path):
    """A bounded fixture input for the isolated button test only."""
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 16000, 2):
            raise ValueError("Use a 16 kHz mono PCM16 WAV.")
        for _ in range(3):
            yield bytes(BLOCK)
            await asyncio.sleep(.4)
        while data := f.readframes(SAMPLES):
            pcm = array.array("h", data)
            yield array.array("f", (v / 32768 for v in pcm)).tobytes().ljust(BLOCK, b"\0")
            await asyncio.sleep(.4)
        for _ in range(90):
            yield bytes(BLOCK)
            await asyncio.sleep(.4)
    raise TimeoutError("No confirmed button result before the test deadline.")


class Live:
    def __init__(self, url, web, prompt):
        if sys.byteorder != "little":
            raise RuntimeError("Use a little-endian client.")
        self.url, self.web, self.prompt = url, web, prompt
        self.audio = asyncio.Queue(64)
        self.epoch = 0
        self.sent = 0
        self.latest = -1

    async def connect(self, session):
        target = urlsplit(self.url)
        origin = ("https" if target.scheme == "wss" else "http") + "://" + target.netloc
        prompt = self.prompt
        if self.web and prompt is None:
            status = origin + target.path.rsplit("/", 1)[0] + "/status"
            async with session.get(status, allow_redirects=False, timeout=10) as response:
                if response.status != 404:
                    response.raise_for_status()
                    presets = (await response.json()).get("system_prompt_presets", {})
                    prompt = presets.get("gui")
            if not prompt:
                prompt = Path(__file__).with_name("desktop_prompt.txt").read_text(encoding="utf-8")
        self.ws = await session.ws_connect(self.url, origin=origin if self.web else None,
                                           max_msg_size=4 << 20, heartbeat=15)
        await self.ws.send_json(start_message(self.web, prompt))
        hello = await self.ws.receive_json(timeout=45)
        check_ready(hello, self.web)
        print("Live ready.", "Web preview" if self.web else "HF Thinker", flush=True)

    async def close(self):
        # Let the gateway release the session before closing the transport.
        if self.ws.closed:
            return
        try:
            async with asyncio.timeout(2):
                await self.ws.send_json({"type": "stop" if self.web else "end"})
                async for _ in self.ws:
                    pass
        except (TimeoutError, aiohttp.ClientError, ConnectionError):
            pass
        finally:
            await self.ws.close()

    async def send(self, stream):
        try:
            async for block in stream:
                if len(block) != BLOCK or self.sent - self.latest > 21:
                    raise RuntimeError("Live is falling behind. Session stopped.")
                await asyncio.wait_for(self.ws.send_bytes(block), 4)
                self.sent += 1
        finally:
            await stream.aclose()

    async def receive(self, accept):
        async for message in self.ws:
            if message.type != aiohttp.WSMsgType.TEXT:
                raise RuntimeError("Unexpected Live message.")
            event = json.loads(message.data)
            kind = event.get("type", "chunk")
            if kind in {"error", "ended", "stopped", "input_skipped"}:
                raise RuntimeError("Live session stopped or skipped input.")
            if kind == "chunk":
                self.latest = max(self.latest, event["seq"])
                if not self.web and event.get("text"):
                    print("Live:", event["text"], flush=True)
                accept(event)
            elif kind == "text":
                print("Live:", event.get("text", ""), flush=True)
            elif kind == "cancel_audio":
                self.epoch = max(self.epoch, event["epoch"])
            elif kind == "audio_packet" and event["packet"]["type"] == "audio":
                self.audio.put_nowait(event["packet"])
        raise ConnectionError("Live disconnected")

    async def play(self, muted=False):
        out = None
        try:
            while True:
                packet = await self.audio.get()
                epoch = packet["epoch"]
                if epoch < self.epoch:
                    continue
                data = base64.b64decode(packet["pcm_f32_base64"], validate=True)
                if packet["sample_rate"] != 24000 or len(data) != packet["samples"] * 4:
                    raise ValueError("Unexpected Live audio format")
                if out is None and not muted:
                    import sounddevice as sd

                    out = sd.RawOutputStream(channels=1, samplerate=24000, dtype="float32")
                    out.start()
                for offset in range(0, len(data), 1920):
                    if epoch < self.epoch:
                        break
                    part = data[offset:offset+1920]
                    if muted:
                        await asyncio.sleep(len(part)/96000)
                    else:
                        write = asyncio.create_task(asyncio.to_thread(out.write, part))
                        try:
                            await asyncio.shield(write)
                        except asyncio.CancelledError:
                            # A cancelled await cannot stop a native write in progress.
                            await write
                            raise
                if epoch >= self.epoch:
                    await self.ws.send_json(dict(type="playback", speech_id=packet["speech_id"],
                                                 epoch=epoch, played_samples=packet["audio_samples_end"]))
        finally:
            if out:
                out.abort()
                out.close()

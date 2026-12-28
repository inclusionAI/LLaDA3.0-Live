"""Exercise the HF call bridge with no microphone, weights or GPU."""

import asyncio
from contextlib import nullcontext
import json
from types import SimpleNamespace

import numpy as np

from serve_web import Conversation, call_error


class Socket:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.events = asyncio.Queue()

    async def recv(self):
        return await self.incoming.get()

    async def __aiter__(self):
        while True:
            yield await self.recv()

    async def send(self, data):
        await self.events.put(json.loads(data))

    async def until(self, kind):
        while True:
            event = await asyncio.wait_for(self.events.get(), timeout=3)
            if event["type"] == kind:
                return event


def test_interruption_during_generation():
    spoken = []

    def stream(fragments, **options):
        for text in fragments:
            spoken.append(text)
            yield np.zeros(1920, dtype=np.float32)

    def step(wave, **options):
        assert wave.shape == (6400,)
        return dict(
            state="response",
            raw="hello<delegation>private",
            text_token_ids=[1],
            attributes=[],
            delegations=[],
            delegation_started=False,
            turn_eos=False,
        )

    async def replay():
        ws = Socket()
        tokenizer = SimpleNamespace(
            decode=lambda ids, **kw: "hello" if ids == [1] else ""
        )
        call = SimpleNamespace(step=step, prompt=dict(text="test", prefix_tokens=1))
        model = SimpleNamespace(new_duplex_session=lambda *a, **kw: nullcontext(call))
        session = Conversation(ws, tokenizer, SimpleNamespace(synthesize_stream=stream))
        await ws.incoming.put(json.dumps(dict(type="start", chunk_ms=400)))
        running = asyncio.create_task(session.run(model, {}))
        try:
            ready = await ws.until("ready")
            assert ready["playback_lead_ms"] == 400
            assert ready["preview_only"] is True
            await ws.incoming.put(bytes(25600))
            assert (await ws.until("audio_packet"))["packet"]["epoch"] == 0
            # The speaker is now waiting for more text. Interrupt without an ACK.
            await ws.incoming.put('{"type":"interrupt"}')
            assert (await ws.until("cancel_audio"))["epoch"] == 1
            await ws.incoming.put(b"\0")
            assert (await ws.until("chunk"))["seq"] == 1
        finally:
            await ws.incoming.put('{"type":"stop"}')
            await asyncio.wait_for(running, timeout=3)

    asyncio.run(replay())
    assert spoken == ["hello"]


def test_protocol_error_does_not_include_tokens():
    for error in (
        "Missing duplex im_end",
        "missing im_end within generation budget: [123]",
    ):
        assert "123" not in call_error(error, "123")
    assert call_error("other", "fallback") == "fallback"

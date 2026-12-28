"""Exercise playback backpressure, stale audio and interrupt release."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from web.playback import PlaybackWindow


def packet(sid, end, epoch=0):
    return {
        "speech_id": sid,
        "epoch": epoch,
        "audio_samples_end": end,
        "samples": 2400,
        "sample_rate": 24000,
    }


async def main():
    # The default 400 ms budget fits five 80 ms MTP packets across turns.
    window = PlaybackWindow()
    for n in range(1, 6):
        assert await window.admit(dict(packet("a", n * 1920), samples=1920))
    blocked = asyncio.create_task(window.admit(dict(packet("b", 1920), samples=1920)))
    await asyncio.sleep(0)
    assert not blocked.done()
    await window.acknowledge("a", 0, 1920)
    assert await asyncio.wait_for(blocked, 1)

    window = PlaybackWindow(0.2)
    assert await window.admit(packet("a", 2400))
    assert await window.admit(packet("a", 4800))
    blocked = asyncio.create_task(window.admit(packet("a", 7200)))
    await asyncio.sleep(0)
    assert not blocked.done()
    await window.acknowledge("a", 0, 1200)
    assert not blocked.done()
    await window.acknowledge("a", 0, 2400)
    assert await asyncio.wait_for(blocked, 1)
    # A new speech is also constrained by previous unplayed audio.
    blocked = asyncio.create_task(window.admit(packet("b", 2400)))
    await asyncio.sleep(0)
    assert not blocked.done()
    await window.cancel(1)
    assert not await asyncio.wait_for(blocked, 1)
    assert not await window.admit(packet("a", 9600))
    assert await window.admit(packet("b", 2400, 1))
    await window.acknowledge("a", 0, 100000)  # stale ACK ignored
    try:
        await window.acknowledge("b", 1, 2401)
    except ValueError:
        pass
    else:
        raise AssertionError("future playback acknowledged")
    print(
        "PLAYBACK_PASS: actual ACK window, cross-response bound, cancel wakeup, stale rejection"
    )


asyncio.run(main())

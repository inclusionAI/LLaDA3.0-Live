"""Verify SRT packed attention and cancellation on real streaming speech slots."""

import asyncio
import base64
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / "src/talker")]
from duplex_live.mtp_sglang import SRTTalker  # noqa: E402
from duplex_live.mtp_speech import MTPSpeech  # noqa: E402


def check_attention():
    torch.manual_seed(13)
    q = torch.randn(4, 16, 1, 128, device="cuda").bfloat16()
    k, v = torch.randn(2, 4, 8, 64, 128, device="cuda").bfloat16()
    mask = (
        torch.arange(64, device="cuda")
        >= torch.tensor([0, 3, 31, 63], device="cuda")[:, None, None, None]
    )
    expected = F.scaled_dot_product_attention(
        q.float(),
        k.float().repeat_interleave(2, 1),
        v.float().repeat_interleave(2, 1),
        attn_mask=mask,
    )
    layers = SRTTalker({})
    for m in (mask, (~mask).float() * -1e4):
        out = layers.attention(q, k, v, layers.prepare_mask(m), 128, 2)
        torch.testing.assert_close(
            out.float(), expected.reshape(4, 1, -1), atol=0.02, rtol=0.02
        )


async def verify():
    check_attention()
    tok = Tokenizer.from_file(
        str(Path(os.environ["DUPLEX_LLADA_LIVE_MODEL"]) / "tokenizer.json")
    )
    service = MTPSpeech()
    assert service.backend == "sglang"

    async def run(i, cancel):
        job = await service.create(language="chinese")
        start = time.perf_counter()
        text = (
            "你好，欢迎体验语音合成。今天的天气很好，我们一起去公园散步吧。"
            if i % 2
            else "请你帮我算一下，三加五等于几？答案是八。"
        )
        ids = tok.encode(text, add_special_tokens=False).ids
        for k in range(0, len(ids), 5):
            await job.mapped.push(ids[k : k + 5])
            await asyncio.sleep(0.001)
        await job.mapped.finish()
        job.input_done = True
        count = 0
        while True:
            ev = await asyncio.wait_for(job.events.get(), 30)
            assert ev["speech_id"] == job.id
            if ev["type"] == "audio":
                if count == 0:
                    first = (time.perf_counter() - start) * 1000
                count += 1
                pcm = np.frombuffer(base64.b64decode(ev["pcm_f32_base64"]), "<f4")
                assert np.isfinite(pcm).all() and len(pcm) == 1920
                if cancel and count == 12:
                    t = time.perf_counter()
                    await service.close_stream(job.id)
                    assert (await job.events.get())[
                        "type"
                    ] == "cancelled" and job.events.empty()
                    return dict(
                        first_ms=first,
                        frames=count,
                        cancel_ms=(time.perf_counter() - t) * 1000,
                    )
            else:
                assert (
                    not cancel and ev["type"] == "done" and ev["metrics"]["natural_eos"]
                ), ev
                await service.close_stream(job.id)
                return dict(first_ms=first, frames=count)

    try:
        await service.start()
        assert service.health()["engine"]["decode_cuda_graph"]["cached_graphs"]
        for cancel in (True, False):
            rows = await asyncio.gather(*(run(i, cancel) for i in range(service.slots)))
            print(json.dumps(rows), flush=True)
            assert not service.jobs and not service.failures
        assert "tensorrt" not in sys.modules
        print("SRT_MTP_PASS", service.slots)
    finally:
        await service.stop()


if __name__ == "__main__":
    asyncio.run(verify())

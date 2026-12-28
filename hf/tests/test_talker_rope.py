"""Check the released native decoder and the streaming graph on the same weights."""

import os
from pathlib import Path

import pytest
import torch
from transformers import AutoModel

from llada_live_tts.checkpoint import Checkpoint


@pytest.mark.skipif(
    not os.getenv("LLADA_LIVE_TALKER"), reason="needs a Talker snapshot"
)
@torch.inference_mode()
def test_decoder_frequencies_after_loading():
    path = Path(os.environ["LLADA_LIVE_TALKER"])
    # Use the CPU reference for both load modes. GPU pow can differ by a few ulps.
    expected = 1.0 / (10000.0 ** (torch.arange(0, 64, 2).float() / 64))
    model = AutoModel.from_pretrained(
        path,
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0} if torch.cuda.is_available() else None,
    ).eval()
    decoder = model.speech_decoder
    (rotary,) = [m for m in decoder.modules() if hasattr(m, "inv_freq")]
    for freq in (rotary.inv_freq, rotary.original_inv_freq):
        assert freq.device == next(decoder.parameters()).device
        torch.testing.assert_close(freq.cpu(), expected, rtol=1e-6, atol=0)
    codes = torch.randint(
        2048, (1, 16, 32), generator=torch.Generator().manual_seed(43)
    )
    codes = codes.to(rotary.inv_freq.device)
    audio = decoder(codes)
    assert torch.isfinite(audio).all()
    rotary.inv_freq.copy_(expected)
    torch.testing.assert_close(decoder(codes), audio, rtol=0, atol=0)
    del model, decoder
    stream = Checkpoint(path).graph("acoustic")
    torch.testing.assert_close(stream.decoder.freq, expected, rtol=1e-6, atol=0)

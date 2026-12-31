"""Run the AR Thinker on llama.cpp, with the shared PyTorch audio graphs."""

import json
from pathlib import Path
import sys
import threading

import numpy as np
import torch

from components import AUDIO, Weights
from native import Cache, Model, VOCAB

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hf"))
from hf_duplex import (
    audio_chunks as audio_chunks,
    load_tokenizer,
)
from llada_live_thinker import LLaDA3LiveConfig
from llada_live_thinker.decoding_llada_live import Generation
from llada_live_thinker.duplex_llada_live import LLaDA3LiveDuplexSession
from llada_live_thinker.modeling_llada_live import (
    LLaDA3LiveAudioEncoder,
    LLaDA3LiveMultiModalProjector,
)
from llada_live_tts import LLaDA3LiveTalker
from llada_live_tts.checkpoint import Checkpoint


class AudioTower(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.audio_encoder = LLaDA3LiveAudioEncoder(config.audio_config)
        self.multi_modal_projector = LLaDA3LiveMultiModalProjector(config.audio_config)


class Call(LLaDA3LiveDuplexSession):
    def _prefill(self, system, capacity):
        cache = Cache(self.model.native, capacity, self.model.threads)
        try:
            cache.feed(system, output=False)
        except Exception:
            cache.close()
            raise
        return cache

    def _generate(self, ids, offset, vectors):
        audio = vectors[0].float().cpu().numpy()
        if self.model.split_prefill:
            self.cache.feed(ids[:offset], output=False)
            self.cache.feed(audio, audio=True, output=False)
            scores = self.cache.feed(ids[offset + 5 :])
        else:
            scores = self.cache.prefill(ids, offset, audio)
        tokens = []
        for _ in range(self.max_new_tokens):
            scores[self.model.thinker.config.text_config.mask_token_id] = -np.inf
            token = int(np.argmax(scores))
            tokens.append(token)
            scores = self.cache.feed([token], output=token != self.protocol.im_end)
            if token == self.protocol.im_end:
                break
        return Generation(torch.tensor([tokens]), dict(mode="ar", backend="llama.cpp"))

    def close(self):
        if self.cache is not None:
            self.cache.close()
        super().close()


class Thinker:
    def __init__(
        self, root, profile="Q4_K_M", device="auto", gpu_layers=100, threads=6, *, split_prefill=False
    ):
        self.split_prefill = split_prefill
        self.threads = threads
        path = root / "thinker"
        self.config = LLaDA3LiveConfig(**json.loads((path / "config.json").read_text()))
        cfg = self.config.thinker_config
        if cfg.text_config.self_spec_config["valid_vocab_size"] != VOCAB or threads < 1:
            raise ValueError("Expected the released Live vocabulary and positive thread count")
        self.tokenizer = load_tokenizer(path)
        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        with torch.device("meta"):
            self.thinker = AudioTower(cfg)
        with Weights(path / "audio.gguf", arch=AUDIO) as weights:
            self.thinker.load_state_dict(
                {k: weights.get_tensor(k) for k in weights.keys()}, strict=True, assign=True
            )
        dtype = (
            torch.bfloat16
            if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        if self.device.type == "mps":
            dtype = torch.float16
        self.thinker.to(self.device, dtype=dtype).eval()
        self.thinker._generation_lock = threading.Lock()
        self.native = Model(root / f"LLaDA3.0-Live-Thinker-{profile}.gguf", gpu_layers)

    def new_duplex_session(self, tokenizer=None, *, mode="ar", sampling="greedy", **kwargs):
        if (mode, sampling) != ("ar", "greedy"):
            raise ValueError("GGUF inference supports AR greedy")
        return Call(self, tokenizer or self.tokenizer, **kwargs)


def load_talker(root, device, profile="original"):
    if profile == "original":
        checkpoint = Checkpoint(root / "talker", filename="talker.gguf", opener=Weights)
    else:
        from packed import PackedCheckpoint

        checkpoint = PackedCheckpoint(root / "talker", profile)
    # The packed Talker kernels run on CPU or CUDA. MPS is for the audio tower.
    return LLaDA3LiveTalker.from_pretrained(checkpoint, device="cpu" if device == "mps" else device)

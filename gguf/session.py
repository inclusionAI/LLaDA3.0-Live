"""One Live conversation with a GGML audio tower and a llama.cpp AR session."""

import json
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter

import numpy as np

from duplex_common import MAX_DUPLEX_TOKENS, Tok
from native import Cache, GreedyCache, Model
from speech import Audio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hf/llada_live_thinker"))
from duplex_protocol import DuplexProtocol
from system_prompt import session_prompt


class Thinker:
    def __init__(
        self,
        root,
        profile,
        device,
        gpu_layers,
        threads,
        *,
        context=8192,
        audio_profile="original",
        thinker_device="auto",
        reference_decode=False,
        split_prefill=False,
    ):
        self.spec = json.loads((root / "thinker/config.json").read_text())["duplex"]
        self.tokenizer = Tok(root / "thinker")
        self.threads = threads
        self.context = context
        self.reference = reference_decode or split_prefill
        self.split = split_prefill
        self.audio = Audio(root, device, threads, audio_profile)
        self.native = Model(root / f"LLaDA3.0-Live-Thinker-{profile}.gguf", gpu_layers, thinker_device)
        self.lock = Lock()

    def new_duplex_session(self, tokenizer=None, *, system_prompt=None, mode="ar", sampling="greedy"):
        if (mode, sampling) != ("ar", "greedy"):
            raise ValueError("The GGUF runtime supports AR greedy")
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("GGML streaming state already in use")
        try:
            self.audio.reset()
            return Call(self, tokenizer or self.tokenizer, system_prompt)
        except Exception:
            self.lock.release()
            raise


class Call:
    def __init__(self, model, tokenizer, prompt):
        self.model = model
        self.protocol = DuplexProtocol(tokenizer, model.spec["protocol"])
        self.prompt = session_prompt(prompt, model.spec["system_prompt"])
        system = self.protocol.system_ids(self.prompt["text"])
        if len(system) + len(self.protocol.chunk_ids(first=True)[0]) + MAX_DUPLEX_TOKENS > model.context:
            raise ValueError("Context exhausted by system prompt")
        if model.reference:
            self.cache = Cache(model.native, model.context, model.threads)
            self.cache.feed(system, output=False)
        else:
            self.cache = GreedyCache(model.native, model.context, model.threads, system)

    def generate(self, ids, offset, z):
        cache, eos = self.cache, self.protocol.im_end
        if not self.model.reference:
            return cache.generate(ids, offset, z, eos)
        if self.model.split:
            cache.feed(ids[:offset], output=False)
            cache.feed(z, audio=True, output=False)
            scores = cache.feed(ids[offset + 5 :])
        else:
            scores = cache.prefill(ids, offset, z)
        out = []
        for _ in range(MAX_DUPLEX_TOKENS):
            scores[156894] = -np.inf
            token = int(np.argmax(scores))
            out.append(token)
            scores = cache.feed([token], output=token != eos)
            if token == eos:
                return out
        raise RuntimeError("Missing duplex im_end")

    def step(self, audio, *, prefix=""):
        if self.cache is None:
            raise RuntimeError("Session closed")
        seq = self.model.audio.seen
        ids, offset = self.protocol.chunk_ids(seq == 0, prefix)
        if self.cache.length + len(ids) + MAX_DUPLEX_TOKENS > self.cache.capacity:
            raise ValueError("Context exhausted. Open a new session")
        try:
            start = perf_counter()
            z = self.model.audio.encode(np.asarray(audio, dtype=np.float32))
            encoded = perf_counter()
            tokens = self.generate(ids, offset, z)
            end = perf_counter()
            return dict(
                **self.protocol.parse(tokens),
                seq=seq,
                cache_tokens=self.cache.length,
                audio_ms=round((encoded - start) * 1000, 3),
                language_ms=round((end - encoded) * 1000, 3),
                stats=dict(mode="ar", backend="GGML / llama.cpp", sampling="greedy"),
            )
        except Exception:
            self.close()
            raise

    def close(self):
        if self.cache is not None:
            self.cache.close()
            self.cache = None
            self.model.lock.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

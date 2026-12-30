"""400 ms duplex sessions.

Events carry the parsed fields of the PyTorch sessions and a subset of their stats.
"""

import json
from collections import deque
from pathlib import Path

import mlx.core as mx
import numpy as np
from transformers import WhisperFeatureExtractor

from llada_live_thinker.duplex_protocol import MAX_DUPLEX_TOKENS, DuplexProtocol
from llada_live_thinker.system_prompt import session_prompt

from .model import AudioEncoder, TextModel, limit_buffer_cache


class Cache:
    def __init__(self, layers, capacity):
        self.states = [None] * layers
        self.capacity = capacity
        self.length = 0


class MLXThinker:
    def __init__(self, path):
        path = Path(path)
        self.config = json.loads((path / "config.json").read_text())
        weights = mx.load(str(path / "model.safetensors"))
        take = weights.pop
        self.text = TextModel(take, self.config["thinker_config"]["text_config"])
        self.audio = AudioEncoder(take, self.config["thinker_config"]["audio_config"])
        # Only the self-speculative draft head may stay unused.
        extra = [k for k in weights if "_conv1d_right." not in k]
        if extra:
            raise ValueError(f"Unused Thinker weights: {extra[:4]}")

    def new_duplex_session(self, tokenizer, **options):
        return MLXDuplexSession(self, tokenizer, **options)


def load_model(path):
    limit_buffer_cache()
    return MLXThinker(path)


class MLXDuplexSession:
    def __init__(
        self, model, tokenizer, *, system_prompt=None, mode="ar", sampling="greedy",
        capacity=32768, **_
    ):
        if mode != "ar" or sampling != "greedy":
            raise ValueError("The MLX backend supports greedy AR decoding only")
        cfg = model.config["duplex"]
        self.model = model
        self.protocol = DuplexProtocol(tokenizer, cfg["protocol"])
        if self.protocol.pad != model.config["thinker_config"]["audio_token_id"]:
            raise ValueError("Audio placeholder does not match the model")
        self.extractor = WhisperFeatureExtractor.from_dict(dict(cfg["feature_extractor"]))
        self.frames = 2 * model.audio.c["n_window"]
        self.history = deque(maxlen=cfg["audio_left_context_chunks"])
        self.seen = 0
        self.cache = Cache(len(model.text.layers), capacity)
        prompt = session_prompt(system_prompt, cfg["system_prompt"])["text"]
        system = self.protocol.system_ids(prompt)
        self.prompt = dict(text=prompt, prefix_tokens=len(system))
        first = len(self.protocol.chunk_ids(first=True)[0])
        limit = model.config["thinker_config"]["text_config"]["max_position_embeddings"]
        if not len(system) + first + MAX_DUPLEX_TOKENS < capacity <= limit:
            raise ValueError("Invalid context capacity for this prompt and model")
        # The end marker of a chunk is committed together with the next input.
        self.pending = []
        for i in range(0, len(system), 64):
            self._forward(model.text.embeddings[mx.array(system[i : i + 64])])
            mx.eval(self.cache.states)

    def _forward(self, x):
        cache = self.cache
        hidden = self.model.text(x, cache.length, cache.states)
        cache.length += len(x)
        return hidden

    def _next(self, x):
        token = mx.argmax(self.model.text.logits(self._forward(x)[-1:]), axis=-1)
        mx.eval(token, self.cache.states)
        return token.item()

    def step(self, audio, *, prefix=""):
        if self.cache is None:
            raise RuntimeError("Duplex session closed")
        wave = np.asarray(audio, dtype=np.float32)
        if wave.shape != (6400,) or not np.isfinite(wave).all():
            raise ValueError("Expected exactly 6400 finite samples at 16 kHz")
        ids, offset = self.protocol.chunk_ids(first=self.seen == 0, prefix=prefix)
        if self.cache.length + len(ids) + 1 + MAX_DUPLEX_TOKENS > self.cache.capacity:
            raise ValueError("Context exhausted. Open a new session")
        try:
            mel = self.extractor(
                wave, sampling_rate=16000, padding=False, truncation=False, return_tensors="np"
            ).input_features[0]
            mel = np.pad(mel, ((0, 0), (0, self.frames - mel.shape[1])))
            width = self.model.audio.c["d_model"]
            previous = (
                mx.concatenate(list(self.history))
                if self.history
                else mx.zeros((0, width), self.model.audio.dtype)
            )
            current, vectors = self.model.audio.encode(mx.array(mel), previous)
            self.history.append(current)
            table = self.model.text.embeddings
            head, tail = self.pending + ids[:offset], ids[offset + 5 :]
            x = mx.concatenate([table[mx.array(head)], vectors, table[mx.array(tail)]])
            output = [self._next(x)]
            while output[-1] != self.protocol.im_end and len(output) < MAX_DUPLEX_TOKENS:
                output.append(self._next(table[mx.array(output[-1:])]))
            if output[-1] != self.protocol.im_end:
                raise RuntimeError("Missing duplex im_end. Check checkpoint and system prompt")
            self.pending = output[-1:]
            self.seen += 1
            return dict(
                **self.protocol.parse(output),
                seq=self.seen - 1,
                # Includes the end marker that is committed with the next chunk.
                cache_tokens=self.cache.length + len(self.pending),
                stats=dict(mode="ar", output_tokens=len(output), sampling="greedy"),
            )
        except Exception:
            self.close()
            raise

    def close(self):
        self.cache = None
        self.history.clear()
        self.protocol.reset()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

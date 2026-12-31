"""GGUF sidecar loading, stream state and sampling for the native GGML graphs."""

import ctypes as C
import json
from weakref import finalize

import gguf
import numpy as np
from tokenizers import Tokenizer

from duplex_common import log_mel
from native import devices, library, resolve_device

Q = gguf.GGMLQuantizationType


def speech_lib():
    lib = library()
    ptr, i, s, size = C.c_void_p, C.c_int, C.c_char_p, C.c_size_t
    for fn, result, args in [
        (lib.speech_new, ptr, [s, i]),
        (lib.speech_free, None, [ptr]),
        (lib.speech_error, s, []),
        (lib.speech_weight, i, [ptr, s, i, ptr, ptr, size]),
        (lib.speech_build, i, [ptr, s, i]),
        (lib.speech_io, i, [ptr, s, s, ptr, size, C.c_bool]),
        (lib.speech_prefix, i, [ptr, i, C.c_bool]),
        (lib.speech_run, i, [ptr, s, C.c_bool]),
    ]:
        fn.argtypes, fn.restype = args, result
    return lib


def weights(reader, audio, host_table=False):
    names = json.loads(reader.get_field("llada_live.keys").contents())
    tables = {}
    for t in reader.tensors:
        key = names[t.name].removeprefix("talker.")
        shape = tuple(map(int, t.shape[::-1]))
        if host_table and key == "model.text_embedding.weight":
            # Keep the mapped quantized rows, including raw BF16 rows in the original export.
            yield key, shape, t.tensor_type, t.data.reshape(shape[0], -1)
            continue
        if t.tensor_type in (Q.Q4_0, Q.Q5_0, Q.Q8_0):
            yield key, shape, t.tensor_type, t.data
            continue
        if t.tensor_type not in (Q.F32, Q.BF16, Q.F16):
            raise ValueError(f"Unsupported sidecar tensor {key}")
        x = gguf.dequantize(t.data, t.tensor_type).reshape(shape)
        if key.startswith("speech_decoder."):
            key = key.removeprefix("speech_decoder.")
            if "._codebook." in key:
                tables[key] = x
                continue
            if key.endswith(".alpha"):
                x = np.exp(x)
            if key.endswith(".beta"):
                x = np.exp(-x)
            if x.ndim == 3 and key.endswith(".weight"):
                # Convert convolutions to time-major patches and polyphase GEMM.
                if "dwconv" in key:
                    x = x[:, 0].T
                elif (key.startswith("upsample.") and ".0.conv." in key) or ".block.1.conv." in key:
                    x = x.transpose(2, 1, 0).reshape(-1, len(x))
                else:
                    x = x.transpose(0, 2, 1).reshape(len(x), -1)
        dtype = np.float32 if x.ndim == 1 or "dwconv" in key else np.float16
        x = np.ascontiguousarray(x, dtype=dtype)
        yield key, x.shape, Q.F16 if dtype == np.float16 else Q.F32, x
    if not audio:
        for part, n in (("rvq_first", 1), ("rvq_rest", 15)):
            pieces = []
            for i in range(n):
                p = f"quantizer.{part}.vq.layers.{i}._codebook."
                pieces.append(
                    tables[p + "embedding_sum"] / np.maximum(tables[p + "cluster_usage"][:, None], 1e-5)
                )
            x = np.ascontiguousarray(np.concatenate(pieces), np.float32)
            yield part, x.shape, Q.F32, x


class Graphs:
    def __init__(self, path, device, threads, *, audio=False, capacity=256):
        reader = gguf.GGUFReader(path)
        expected = "llada3_live_audio" if audio else "llada3_live_talker"
        if reader.get_field("general.architecture").contents() != expected:
            raise ValueError(f"Expected {expected}")
        if threads <= 0 or not 16 <= capacity <= 8192:
            raise ValueError("Invalid GGML thread count or context")
        self.lib = speech_lib()
        self.device = resolve_device(device, devices(self.lib))
        try:
            self._load(reader, self.device, threads, audio, capacity)
        except RuntimeError as exc:
            if hasattr(self, "close"):
                self.close()
            if (
                device.lower() != "auto"
                or self.device == "cpu"
                or not any(
                    message in str(exc)
                    for message in ("cannot run", "Backend unavailable", "allocation failed")
                )
            ):
                raise
            import warnings

            warnings.warn(f"{exc}. Falling back to CPU for {expected}.", RuntimeWarning)
            self.device = "cpu"
            self._load(reader, self.device, threads, audio, capacity)

    def _load(self, reader, device, threads, audio, capacity):
        self.handle = self.lib.speech_new(device.encode(), threads)
        if not self.handle:
            raise RuntimeError(self.lib.speech_error().decode())
        self.close = finalize(self, self.lib.speech_free, self.handle)
        self.text_table = None
        host_table = device.startswith("Vulkan")
        # Register shapes before allocating a single backend weight buffer.
        for upload in (False, True):
            for name, shape, kind, x in weights(reader, audio, host_table):
                if host_table and name == "model.text_embedding.weight":
                    self.text_table = kind, x
                    continue
                dims = (C.c_int64 * 4)(*shape[::-1], *([1] * (4 - len(shape))))
                self.check(
                    self.lib.speech_weight(
                        self.handle,
                        name.encode(),
                        int(kind),
                        dims,
                        x.ctypes.data if upload else None,
                        x.nbytes,
                    )
                )
                if upload and name == "model.codec_embedding.weight":
                    self.codec = x.astype(np.float32)
        self.names = ("audio",) if audio else ("talk", "mtp", "wave")
        for name in self.names:
            kind = "talk_host" if name == "talk" and self.text_table is not None else name
            self.check(self.lib.speech_build(self.handle, kind.encode(), capacity))

    def check(self, result):
        if result:
            raise RuntimeError(self.lib.speech_error().decode())

    def reset(self):
        for name in self.names:
            self.check(self.lib.speech_run(self.handle, name.encode(), True))

    def run(self, name, outputs, **inputs):
        if name == "talk" and self.text_table is not None:
            kind, rows = self.text_table
            index = inputs.pop("id")
            if not 0 <= index < len(rows):
                raise ValueError("Invalid text token")
            inputs["text"] = gguf.dequantize(rows[index], kind)
        graph = name.encode()
        for key, value in inputs.items():
            dtype = np.int32 if key in ("id", "pos", "ids", "code", "targets") else np.float32
            x = np.ascontiguousarray(value, dtype=dtype)
            self.check(self.lib.speech_io(self.handle, graph, key.encode(), x.ctypes.data, x.nbytes, False))
        self.check(self.lib.speech_run(self.handle, graph, False))
        for key, x in outputs.items():
            self.check(self.lib.speech_io(self.handle, graph, key.encode(), x.ctypes.data, x.nbytes, True))
        return tuple(outputs.values())


def mask(n, pos):
    return np.where(np.arange(n) < n - 1 - pos, -1e9, 0).astype(np.float32)


def component_path(root, part, profile):
    folder = "thinker" if part == "audio" else "talker"
    file = part if profile == "original" else f"{part}-{profile}"
    return root / folder / f"{file}.gguf"


class Audio:
    def __init__(self, root, device, threads, profile="original"):
        self.engine = Graphs(component_path(root, "audio", profile), device, threads, audio=True)
        angle = np.arange(5)[:, None] * np.exp(-np.log(10000) * np.arange(640) / 639)
        self.position = np.concatenate((np.sin(angle), np.cos(angle)), -1).astype(np.float32)
        self.seen = 0

    def reset(self):
        self.engine.reset()
        self.seen = 0

    def encode(self, pcm):
        if pcm.shape != (6400,) or not np.isfinite(pcm).all():
            raise ValueError("Expected 400 ms of finite mono 16 kHz PCM")
        (z,) = self.engine.run(
            "audio",
            dict(vectors=np.empty((5, 1536), np.float32)),
            mel=log_mel(pcm),
            position=self.position,
            mask=mask(45, self.seen * 5 + 4),
        )
        if not np.isfinite(z).all():
            raise RuntimeError("Invalid GGML audio embeddings")
        self.seen += 1
        return z


class Talker:
    backend = "GGML"

    def __init__(self, root, device, threads, profile="Q4_0", capacity=256):
        folder = root / "talker"
        self.cfg = json.loads((folder / "config.json").read_text())
        if self.cfg["feedback_codebooks"] != 16:
            raise ValueError("Expected all 16 codebooks in feedback")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.capacity = capacity
        path = component_path(root, "talker", profile)
        self.engine = Graphs(path, device, threads, capacity=capacity)
        self.cached = None
        self.zero = np.zeros(2048, np.float32)

    def main(self, token, feedback, pos):
        return self.engine.run(
            "talk",
            dict(hidden=np.empty(2048, np.float32), logits=np.empty(3072, np.float32)),
            id=token,
            feedback=feedback,
            pos=pos,
            mask=mask(self.capacity, pos),
        )

    def mtp(self, hidden, code, pos, noise):
        return self.engine.run(
            "mtp",
            dict(codes=np.empty(16, np.int32), feedback=np.empty(2048, np.float32)),
            hidden=hidden,
            code=code,
            pos=pos,
            mask=mask(self.capacity, pos),
            enabled=float(noise is not None),
            noise=noise if noise is not None else np.zeros((15, 50), np.float32),
        )

    def decode(self, codes, frame):
        if codes.shape != (16,) or codes.min() < 0 or codes.max() >= 2048:
            raise ValueError("Invalid speech codebook index")
        ids = codes.copy()
        ids[1:] += np.arange(15, dtype=np.int32) * 2048
        (pcm,) = self.engine.run(
            "wave", dict(pcm=np.empty(1920, np.float32)), ids=ids, pos=frame, mask=mask(72, frame)
        )
        if not np.isfinite(pcm).all():
            raise RuntimeError("Nonfinite waveform")
        return pcm

    def prefix(self, language="chinese", speaker="llada_female", instruct=""):
        tc = self.cfg["talker_config"]
        key = language, speaker, instruct
        bos = self.engine.codec[tc["codec_bos_id"]]
        self.engine.reset()
        if self.cached and self.cached[0] == key:
            count = self.cached[1]
            self.engine.check(self.engine.lib.speech_prefix(self.engine.handle, count, True))
            return count, bos

        def encode(s):
            return self.tokenizer.encode(s, add_special_tokens=False).ids

        role = encode("<|im_start|>assistant\n")
        if instruct:
            role = encode(f"<|im_start|>user\n{instruct}<|im_end|>\n") + role
        if language == "auto":
            control = [tc["codec_nothink_id"], tc["codec_think_bos_id"]]
        else:
            control = [tc["codec_think_id"], tc["codec_think_bos_id"], tc["codec_language_id"][language]]
        control.extend([tc["codec_think_eos_id"], int(self.cfg["speakers"][speaker]["id"])])
        header = [(token, self.zero) for token in role]
        header.extend((self.cfg["tts_pad_token_id"], self.engine.codec[i]) for i in control)
        header.append((self.cfg["tts_bos_token_id"], self.engine.codec[tc["codec_pad_id"]]))
        if len(header) >= self.capacity:
            raise ValueError("Speech prefix exceeds context")
        self.cached = None
        for pos, (token, feedback) in enumerate(header):
            hidden, _ = self.main(token, feedback, pos)
            self.mtp(hidden, 0, pos, None)
        self.engine.check(self.engine.lib.speech_prefix(self.engine.handle, len(header), False))
        self.cached = key, len(header)
        return len(header), bos

    def prewarm(self, *, speaker="llada_female", language="chinese", instruct=""):
        self.prefix(language, speaker, instruct)
        self.decode(np.zeros(16, np.int32), 0)

    def tokens(self, fragments):
        spaces = ""
        n = 0
        for text in fragments:
            text = spaces + text.replace("#3", "，").replace("#4", "。")
            trimmed = text.rstrip(" ")
            spaces = text[len(trimmed) :]
            if not trimmed:
                continue
            raw = f"<|im_start|>assistant\n{trimmed}<|im_end|>\n<|im_start|>assistant\n"
            ids = self.tokenizer.encode(raw, add_special_tokens=False).ids[3:-5]
            for value in ids:
                yield value
                n += 1
                if n == self.cfg["default_pad_after"]:
                    yield self.cfg["tts_pad_token_id"]

    def sample(self, logits, seen, allow_end, rng):
        x = logits.copy()
        penalty = self.cfg["default_repetition_penalty"]
        if seen:
            ids = list(seen)
            x[ids] = np.where(x[ids] < 0, x[ids] * penalty, x[ids] / penalty)
        eos = self.cfg["talker_config"]["codec_eos_token_id"]
        x[2048:] = -np.inf
        if allow_end:
            x[eos] = logits[eos]
        k = self.cfg["default_top_k"]
        top = np.argpartition(-x, k - 1)[:k]
        top = top[np.argsort(-x[top])]
        weights = np.exp((x[top] - x[top[0]]) / self.cfg["default_temperature"])
        probs = weights / weights.sum()
        probs[np.cumsum(probs) - probs > self.cfg["default_top_p"]] = 0
        return int(rng.choice(top, p=probs / probs.sum()))

    @staticmethod
    def segments(fragments):
        """Yield lazy segments. Never wait for the next fragment to emit the current one."""
        from itertools import chain, takewhile

        def pieces():
            # A CJK character takes roughly as much speech time as three ASCII letters.
            units = 0
            for text in fragments:
                start = 0
                for i, char in enumerate(text, 1):
                    units += 1 if char.isascii() else 3
                    if (
                        (units >= 84 and char in "。！？!?；;\n")
                        or (units >= 120 and char in "，、,.:： ")
                        or units >= 168
                    ):
                        yield text[start:i]
                        yield None
                        units, start = 0, i
                if start < len(text):
                    yield text[start:]

        stream = pieces()
        for first in stream:
            yield chain((first,), takewhile(lambda part: part is not None, stream))

    def synthesize_stream(
        self,
        fragments,
        *,
        language="chinese",
        speaker="llada_female",
        instruct="",
        seed=43,
        stats_out=None,
        max_frames=2048,
    ):
        from collections import deque
        from time import perf_counter

        start = perf_counter()
        rng = np.random.default_rng(seed)
        stats = stats_out if stats_out is not None else {}
        stats.update(frames=0, segments=0, eos=False)
        for parts in self.segments(fragments):
            text = iter(self.tokens(parts))
            first = next(text, None)
            if first is None:
                continue
            prefix, feedback = self.prefix(language, speaker, instruct)
            seen = deque(maxlen=self.cfg["default_sliding_seen"])
            ended = False
            for frame in range(max_frames - stats["frames"]):
                token = self.cfg["tts_pad_token_id"]
                if not ended:
                    token = first if frame == 0 else next(text, None)
                    if token is None:
                        ended, token = True, self.cfg["tts_eos_token_id"]
                pos = prefix + frame
                hidden, logits = self.main(token, feedback, pos)
                code = self.sample(logits, seen, ended and frame >= 2, rng)
                if code == self.cfg["talker_config"]["codec_eos_token_id"]:
                    stats["segments"] += 1
                    break
                seen.append(code)
                noise = -np.log(-np.log(rng.uniform(1e-6, 1 - 1e-6, (15, 50))))
                codes, feedback = self.mtp(hidden, code, pos, noise)
                pcm = self.decode(codes, frame)
                if not stats["frames"]:
                    stats["ttfa_ms"] = round(1000 * (perf_counter() - start), 2)
                stats["frames"] += 1
                yield pcm
            else:
                raise RuntimeError("Talker frame limit reached before EOS")
        if not stats["frames"]:
            raise ValueError("No speech tokens")
        stats.update(eos=True, status="eos", wall_s=perf_counter() - start)

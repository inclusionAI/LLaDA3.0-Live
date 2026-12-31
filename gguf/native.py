"""Typed, single-sequence llama.cpp binding. Each call owns a fresh context."""
import ctypes as C
from itertools import count
import os
from pathlib import Path
import sys
from weakref import finalize

import numpy as np

from duplex_common import MAX_DUPLEX_TOKENS

BY_BITS = {3: "Q3_K_M", 4: "Q4_K_M", 5: "Q5_K_M", 6: "Q6_K", 8: "Q8_0"}
PROFILES = (*BY_BITS.values(), "Q4_K_S", "Q5_K_S")
VOCAB = 157215
WIDTH = 1536


class ImportanceData(C.Structure):
    _fields_ = [("name", C.c_char_p), ("values", C.c_void_p), ("size", C.c_size_t)]


def importance_data(path):
    if path is None:
        return None, None
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: np.ascontiguousarray(f[k], dtype=np.float32) for k in f}
    if not arrays or any(not np.isfinite(a).all() or np.any(a < 0) for a in arrays.values()):
        raise ValueError("Invalid importance matrix")
    items = (ImportanceData * (len(arrays) + 1))()
    for i, (key, a) in enumerate(arrays.items()):
        items[i] = ImportanceData(key.encode(), a.ctypes.data, a.size)
    return items, arrays


def library():
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib = C.CDLL(str(Path(__file__).with_name("liblive" + suffix)))
    ptr, i, s = C.c_void_p, C.c_int, C.c_char_p
    for fn, result, args in [
        (lib.live_linear, i, [i, ptr, ptr, ptr, i, i, i, i, i]),
        (lib.live_quantize, i, [s, s, i, i, ptr]),
        (lib.live_device, s, [C.c_size_t, C.c_bool]),
        (lib.live_memory, C.c_bool, [s, C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)]),
        (lib.live_load, ptr, [s, i, s]),
        (lib.live_trace_new, ptr, [C.c_bool]),
        (lib.live_trace_free, None, [ptr]),
        (lib.live_trace_begin, None, [ptr]),
        (lib.live_trace_read, None, [ptr, ptr]),
        (lib.live_free, None, [ptr]),
        (lib.live_new_stats, ptr, []),
        (lib.live_free_stats, None, [ptr]),
        (lib.live_read_stats, i, [ptr, ptr]),
        (lib.live_start, ptr, [ptr, i, i, ptr]),
        (lib.live_context, ptr, [ptr, i, i, ptr, C.c_bool, ptr]),
        (lib.live_next, i, [ptr, ptr, ptr, i, i]),
        (lib.live_sync, None, [ptr]),
        (lib.live_end, None, [ptr]),
        (lib.live_eval_batch, i, [ptr, ptr, ptr, i, i, ptr]),
    ]:
        fn.argtypes, fn.restype = args, result
    return lib


def devices(lib=None):
    """Return the actual GGML device names, omitting auxiliary accelerators."""
    lib = lib or library()
    table = {}
    for i in count():
        name = lib.live_device(i, False)
        if name is None:
            break
        if name == b"CPU" or name.startswith((b"CUDA", b"MTL", b"Vulkan")):
            table[name.decode()] = lib.live_device(i, True).decode(errors="replace")
    return table


def resolve_device(name, available):
    if name.lower() == "auto":
        for prefix in ("CUDA", "MTL", "Vulkan"):
            for device, desc in available.items():
                if device.startswith(prefix) and "llvmpipe" not in desc.lower():
                    return device
        return "cpu"
    if name.lower() == "cpu":
        return "cpu"
    aliases = {"cuda": "cuda0", "metal": "mtl0", "vulkan": "vulkan0"}
    wanted = aliases.get(name.lower(), name.lower())
    for device in available:
        if device.lower() == wanted:
            return device
    raise ValueError(f"Device {name!r} unavailable. Detected: {', '.join(available)}")


def device_memory(name):
    free, total = C.c_size_t(), C.c_size_t()
    if not library().live_memory(name.encode(), C.byref(free), C.byref(total)):
        raise ValueError(f"Device {name!r} unavailable")
    return min(free.value, total.value), total.value


class Model:
    def __init__(self, path, gpu_layers=100, device="auto"):
        self.lib = library()
        target = None if device.lower() == "auto" else resolve_device(device, devices(self.lib)).encode()
        self.handle = self.lib.live_load(os.fsencode(path), gpu_layers, target)
        if not self.handle:
            raise RuntimeError(f"Cannot load Live Thinker from {path}")
        finalize(self, self.lib.live_free, self.handle)


class Cache:
    def __init__(self, model, capacity, threads):
        self.model, self.capacity, self.length = model, capacity, 0
        self.handle = model.lib.live_start(model.handle, capacity, threads, getattr(model, "stats", None))
        if not self.handle:
            raise RuntimeError("llama.cpp context allocation failed")
        self.close = finalize(self, model.lib.live_end, self.handle)
        self.logits = np.empty(VOCAB, dtype=np.float32)

    def feed(self, values, *, audio=False, output=True):
        return self._eval(None, values, 0, output) if audio else self._eval(values, None, 0, output)

    def prefill(self, ids, offset, vectors):
        """Replace five audio placeholders in place, retaining the ChatML positions."""
        if ids is None or vectors is None or not isinstance(offset, (int, np.integer)):
            raise ValueError("Expected token IDs, an integer offset and audio vectors")
        return self._eval(ids, vectors, int(offset), True)

    def _eval(self, ids, vectors, offset, output):
        if not self.close.alive:
            raise RuntimeError("Session closed")
        tokens = audio = None
        if ids is not None:
            x = np.asarray(ids)
            if (x.ndim != 1 or not x.size or x.dtype.kind not in "iu" or
                    x.min() < 0 or x.max() >= VOCAB):
                raise ValueError("Invalid token IDs")
            tokens = np.ascontiguousarray(x, dtype=np.int32)
        n = len(tokens) if tokens is not None else 5
        if vectors is not None:
            audio = np.ascontiguousarray(vectors, dtype=np.float32)
            if audio.shape != (5, WIDTH) or not np.isfinite(audio).all() or not 0 <= offset <= n - 5:
                raise ValueError("Expected five finite audio embeddings at a valid offset")
        if self.length + n > self.capacity:
            raise ValueError("Insufficient context capacity")
        code = self.model.lib.live_eval_batch(
            self.handle, tokens.ctypes.data if tokens is not None else None,
            audio.ctypes.data if audio is not None else None, n, offset,
            self.logits.ctypes.data if output else None,
        )
        if code or (output and not np.isfinite(self.logits).all()):
            raise RuntimeError(f"Invalid llama.cpp evaluation at {self.length} (status {code})")
        self.length += n
        return self.logits if output else None


if __name__ == "__main__":
    import argparse
    import gguf
    ap = argparse.ArgumentParser(description="Quantize a BF16 Live Thinker with llama.cpp")
    ap.add_argument("source", type=Path)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--imatrix", type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--bits", nargs="+", type=int, choices=BY_BITS)
    group.add_argument("--profiles", nargs="+", choices=PROFILES)
    args = ap.parse_args()
    if not args.source.name.endswith("-BF16.gguf") or args.threads <= 0:
        ap.error("Expected a *-BF16.gguf input and a positive thread count")
    matrix, arrays = importance_data(args.imatrix)
    profiles = [BY_BITS[b] for b in args.bits] if args.bits else args.profiles or PROFILES
    if "Q8_0" in profiles and arrays is not None:
        # Load PyTorch's CUDA dependencies before loading llama.cpp.
        from fit import refit_q8
    lib = library()
    for profile in profiles:
        ftype = gguf.LlamaFileType["MOSTLY_" + profile].value
        name = args.source.name.removesuffix("-BF16.gguf")
        target = args.source.with_name(f"{name}-{profile}.gguf")
        tmp = target.with_suffix(".partial")
        if lib.live_quantize(os.fsencode(args.source), os.fsencode(tmp), ftype, args.threads, matrix):
            raise RuntimeError(f"Failed to quantize {target}")
        if profile == "Q8_0" and arrays is not None:
            refit_q8(args.source, tmp, arrays)
        tmp.replace(target)


class GreedyCache:
    """Sample in llama.cpp and commit im_end separately to preserve MoE batch shapes."""

    def __init__(self, model, capacity, threads, system, *, trace=None):
        self.model = model
        self.capacity = capacity
        self.handle = model.lib.live_context(model.handle, capacity, threads, None, True, trace)
        if not self.handle:
            raise RuntimeError("Cannot create llama.cpp sampler context")
        self.close = finalize(self, model.lib.live_end, self.handle)
        x = np.ascontiguousarray(system, dtype=np.int32)
        if model.lib.live_eval_batch(self.handle, x.ctypes.data, None, len(x), 0, None):
            self.close()
            raise RuntimeError("System prompt prefill failed")
        self.length = len(x)

    def generate(self, ids, offset, vectors, eos, limit=MAX_DUPLEX_TOKENS, *, forced=None):
        # The startup probe times the real sampler but commits a fixed-length reply.
        if forced is not None:
            if (not 1 <= len(forced) <= limit or forced[-1] != eos or eos in forced[:-1]
                    or not all(isinstance(t, int) and 0 <= t < VOCAB for t in forced)):
                raise ValueError("Invalid forced reply")
            limit = len(forced)
        x = np.asarray(ids)
        z = np.ascontiguousarray(vectors, dtype=np.float32)
        if (not self.close.alive or x.ndim != 1 or x.dtype.kind not in "iu"
                or not 0 <= offset <= len(x)-5 or x.min() < 0 or x.max() >= VOCAB
                or z.shape != (5, WIDTH) or not np.isfinite(z).all()
                or self.length + len(x) + limit > self.capacity):
            raise ValueError("Invalid or oversized generation request")
        x = np.ascontiguousarray(x, dtype=np.int32)
        ptr = z.ctypes.data
        out = []
        single = np.empty(1, np.int32)
        for index in range(limit):
            token = self.model.lib.live_next(self.handle, x.ctypes.data, ptr, len(x), offset)
            if token < 0:
                self.close()
                raise RuntimeError(f"llama.cpp generation failed ({token})")
            if forced is not None:
                token = forced[index]
            out.append(token)
            if token == eos:
                single[0] = eos
                if self.model.lib.live_eval_batch(self.handle, single.ctypes.data, None, 1, 0, None):
                    self.close()
                    raise RuntimeError("Failed to commit im_end")
                self.length += len(ids) + len(out)
                return out
            single[0] = token
            x, ptr, offset = single, None, 0
        self.close()
        raise RuntimeError("Missing im_end in Live output")

"""Keep quantized Talker projections and the text table packed at runtime."""
from functools import lru_cache

import gguf
import torch
import torch.nn.functional as F

from components import Q, MIXED, TALKER_TYPES, Weights
from native import library
from llada_live_tts.checkpoint import Checkpoint
from llada_live_tts.graphs import Acoustic, Prefix, Talker, TextEmbedding

_cpu = lru_cache(maxsize=1)(library)


def linear(x, w, kind):
    _, size = gguf.GGML_QUANT_SIZES[kind]
    k = x.shape[-1]
    if (k <= 0 or k % 32 or w.ndim != 2 or w.shape[1] != k // 32 * size
            or w.dtype != torch.uint8 or not w.is_contiguous() or x.device != w.device):
        raise ValueError("Invalid packed projection")
    x = x.float().contiguous()
    if x.is_cuda:
        from matvec import linear as cuda_linear
        return cuda_linear(x, w, size)
    if x.device.type != "cpu":
        raise ValueError("Expected a CPU or CUDA tensor")
    y = x.new_empty((*x.shape[:-1], w.shape[0]))
    if _cpu().live_linear(int(kind), w.data_ptr(), x.data_ptr(), y.data_ptr(),
                          w.shape[0], k, w.shape[1], x.numel() // k, torch.get_num_threads()):
        raise RuntimeError("GGML projection failed")
    return y


def lookup(ids, table):
    # Each Q8_0 block begins with a little-endian FP16 scale.
    rows = table.index_select(0, ids.flatten()).reshape(-1, 34)
    scales = rows[:, :2].view(torch.float16).float()
    return (rows[:, 2:].view(torch.int8).float() * scales).reshape(*ids.shape, -1)


class QuantizedEmbedding(TextEmbedding):
    def forward(self, ids):
        x = lookup(ids, self["model.text_embedding.weight"])
        return self.linear(F.silu(self.linear(x, "text_projection.linear_fc1", True)),
                           "text_projection.linear_fc2", True)


class QuantizedTalker(Talker):
    def __init__(self, tensors, kind):
        super().__init__(tensors)
        self.kind = kind

    def linear(self, x, name, bias=False):
        w = self[name + ".weight"]
        if w.dtype != torch.uint8:
            return super().linear(x, name, bias)
        y = linear(x, w, self.kind)
        return y + self[name + ".bias"] if bias else y


class PackedTemporal:
    def linear(self, x, name, bias=False):
        w = self[name + ".weight"]
        if w.dtype != torch.uint8:
            return super().linear(x, name, bias)
        kind = Q.Q8_0 if w.shape[-1] * 32 == x.shape[-1] * 34 else Q.Q4_0
        y = linear(x, w, kind)
        return y + self[name + ".bias"] if bias else y


class PackedAcoustic(PackedTemporal, Acoustic):
    pass


class PackedPrefix(PackedTemporal, Prefix):
    pass


class PackedCheckpoint(Checkpoint):
    def __init__(self, root, profile):
        self.profile = profile
        self.kind = Q.Q4_0 if profile == MIXED else TALKER_TYPES[profile]
        super().__init__(root, filename=f"talker-{profile}.gguf", opener=Weights)

    def _parameter(self, source, key):
        if source.profile != self.profile:
            raise ValueError("Talker profile and filename disagree")
        tensor = source.get_tensor(key)
        return tensor if tensor.dtype == torch.uint8 else tensor.float()

    def graph(self, stage, shared=None, *, classes=None):
        return super().graph(stage, shared, classes={
            "text_embedding": QuantizedEmbedding,
            "mtp_prefix": PackedPrefix,
            "acoustic": PackedAcoustic,
            "talker": lambda tensors: QuantizedTalker(tensors, self.kind),
        })

"""Shape-specialized block self-speculation CUDA graphs with stable input/metadata storage.

The worker owns these graphs; SGLang's generic target graph dispatcher remains
separate. Capture is lazy, outside measurements after explicit shape warmup.
No prefix length or physical request slot is baked into captured GPU work.
"""

import copy
import logging
from time import perf_counter

import torch

from sglang.srt.model_executor.forward_context import ForwardContext, forward_context


_WORKSPACE_FIELDS = {
    "attn_logits",
    "attn_lse",
    "swa_attn_logits",
    "lean_Mp",
    "lean_Lp",
    "lean_Op",
    "lean_locks",
}


def _clone_record(record):
    result = copy.copy(record)
    for name, value in vars(record).items():
        if torch.is_tensor(value):
            setattr(result, name, value.clone())
    if getattr(record, "spec_info", None) is not None:
        result.spec_info = _clone_record(record.spec_info)
    return result


def _copy_record(target, source):
    for name, value in vars(source).items():
        if torch.is_tensor(value):
            old = getattr(target, name)
            if old.shape != value.shape:
                raise ValueError(f"CLOVER graph input changed shape: {name}")
            old.copy_(value)
        elif name != "spec_info" and isinstance(
            value, (int, float, bool, str, list, tuple, type(None))
        ):
            # Host mirrors size native metadata allocations. Leaving the old
            # prefix/seq_lens_sum here causes undersized buffers on later rounds.
            setattr(target, name, copy.copy(value))
    if getattr(source, "spec_info", None) is not None:
        _copy_record(target.spec_info, source.spec_info)


class _Metadata:
    def __init__(self, backend, batch, capacity):
        self.backend = backend
        backend.init_forward_metadata(batch)
        self.parts = []
        for child in backend.attn_backend_list:
            original = child.forward_metadata
            stable = copy.copy(original)
            for name, value in vars(original).items():
                if torch.is_tensor(value):
                    shape = value.shape
                    if name.endswith("kv_indices"):
                        shape = (
                            max(value.numel(), batch.input_ids.numel() * capacity),
                        )
                    elif name == "custom_mask":
                        shape = (
                            max(
                                value.numel(), batch.input_ids.numel() * (capacity + 32)
                            ),
                        )
                    buffer = torch.empty(shape, dtype=value.dtype, device=value.device)
                    if name not in _WORKSPACE_FIELDS:
                        buffer.reshape(-1)[: value.numel()].copy_(value.reshape(-1))
                    setattr(stable, name, buffer)
            self.parts.append((child, stable))
        self.bind()

    def bind(self):
        for child, stable in self.parts:
            child.forward_metadata = stable

    def update(self, batch):
        self.backend.init_forward_metadata(batch)
        for child, stable in self.parts:
            for name, value in vars(child.forward_metadata).items():
                if torch.is_tensor(value) and name not in _WORKSPACE_FIELDS:
                    buffer = getattr(stable, name)
                    if buffer is None or value.numel() > buffer.numel():
                        raise ValueError(
                            f"CLOVER graph metadata capacity exceeded: {name}"
                        )
                    buffer.reshape(-1)[: value.numel()].copy_(value.reshape(-1))
        self.bind()


def _pin_chunk_maps(metadata):
    from sglang.kernels.ops.attention.fla.index import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
        prepare_lens,
    )

    cu = metadata.parts[1][1].query_start_loc
    return [
        prepare_lens(cu),
        prepare_chunk_indices(cu, 64),
        prepare_chunk_offsets(cu, 64),
    ]


class _Entry:
    def __init__(self, capacity, batch, backend, body):
        self.batch = _clone_record(batch)
        self.batch.dllm_cuda_graph_capture = True
        self.metadata = _Metadata(backend, self.batch, capacity)
        # FLA's global tensor cache keeps only four entries. Pin the cached
        # chunk maps for this graph so later lengths/prefills cannot free a
        # buffer whose address is embedded in captured kernels.
        self.chunk_maps = _pin_chunk_maps(self.metadata)
        self.graph = torch.cuda.CUDAGraph()
        self.metadata.bind()
        with forward_context(ForwardContext(attn_backend=backend)):
            with torch.cuda.graph(self.graph):
                self.output = body(self.batch)

    def run(self, batch):
        _copy_record(self.batch, batch)
        self.batch.dllm_cuda_graph_capture = True
        self.metadata.update(self.batch)
        self.graph.replay()
        return self.output


class BlockSpecCudaGraphs:
    def __init__(self, runner):
        # A full speculative block may extend beyond the last deliverable
        # token. MLA expands one KV row per block position, so graph replay
        # needs the same headroom as the scheduler's request-to-token table.
        self.capacity = runner.req_to_token_pool.max_context_len
        self.entries = {}

    def run(self, phase, batch, backend, body):
        key = (phase, batch.input_ids.numel())
        if key not in self.entries:
            started = perf_counter()
            self.entries[key] = _Entry(self.capacity, batch, backend, body)
            logging.getLogger(__name__).info(
                "Block self-spec CUDA Graph captured: phase=%s width=%d in %.3fs",
                phase,
                key[1],
                perf_counter() - started,
            )
        return self.entries[key].run(batch)

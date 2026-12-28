"""Clover block MLA using the same attention kernel as AR decode.

Each query sees its causal prefix during verify. For an all-noisy Clover
preview each query sees the entire committed prefix and current block.
Only attention metadata expands the query rows in either case.
"""

from dataclasses import replace

import torch

from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.model_executor.forward_batch_info import ForwardMode


def _is_full_block_preview(batch):
    return (
        getattr(batch, "clover_preview", False)
        and getattr(batch, "dllm_force_bidir_mask", False)
        and getattr(batch, "dllm_num_clean", None) == [0] * batch.batch_size
    )


class CloverMLATritonBackend(TritonAttnBackend):
    def __init__(self, model_runner, width):
        super().__init__(
            model_runner,
            kv_indptr_buf=torch.zeros(
                model_runner.req_to_token_pool.size * width + 1,
                dtype=torch.int32,
                device=model_runner.device,
            ),
        )
        if not self.use_mla or self.dcp_size != 1 or self.sliding_window_size:
            raise ValueError(
                "Clover block attention requires single-GPU MLA without SWA"
            )
        self._block_decode_batch = None

    def init_forward_metadata(self, forward_batch):
        self._block_decode_batch = None
        if _is_full_block_preview(forward_batch):
            width = forward_batch.extend_seq_lens_cpu[0]
            # Preview seq_lens already includes the temporary block. Every
            # position reads all its keys, including those to its right.
            lengths = forward_batch.seq_lens.repeat_interleave(width)
            lengths_cpu = forward_batch.seq_lens_cpu.repeat_interleave(width)
        elif forward_batch.forward_mode.is_target_verify():
            width = forward_batch.spec_info.draft_token_num
            live_cpu = forward_batch.spec_info.live_seq_lens_cpu
            if live_cpu is None:
                raise ValueError(
                    "Clover MLA verify requires explicit committed lengths"
                )
            offsets = torch.arange(1, width + 1, device=self.device)
            lengths = (forward_batch.seq_lens[:, None] + offsets).reshape(-1)
            lengths_cpu = (live_cpu[:, None] + torch.arange(1, width + 1)).reshape(-1)
        else:
            return super().init_forward_metadata(forward_batch)
        self._block_decode_batch = replace(
            forward_batch,
            forward_mode=ForwardMode.DECODE,
            batch_size=forward_batch.batch_size * width,
            req_pool_indices=forward_batch.req_pool_indices.repeat_interleave(width),
            seq_lens=lengths,
            seq_lens_cpu=lengths_cpu,
            orig_seq_lens=lengths.clone(),
            seq_lens_sum=int(lengths_cpu.sum()),
            spec_info=None,
        )
        # Repeated request ids only gather KV; no additional request/state
        # slots are allocated and KDA keeps its original chain metadata.
        return super().init_forward_metadata(self._block_decode_batch)

    def forward_extend(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs
    ):
        if not (
            forward_batch.forward_mode.is_target_verify()
            or _is_full_block_preview(forward_batch)
        ):
            return super().forward_extend(
                q, k, v, layer, forward_batch, save_kv_cache, **kwargs
            )
        if self._block_decode_batch is None:
            raise RuntimeError("Clover MLA block metadata was not initialized")
        return super().forward_decode(
            q, k, v, layer, self._block_decode_batch, save_kv_cache, **kwargs
        )

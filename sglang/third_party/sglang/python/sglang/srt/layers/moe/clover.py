"""Scoped SM90 expert GEMM configuration shared by the LLaDA-Live Clover decoders."""

from contextlib import nullcontext

import torch


def supports_clover_tuned_moe(runner):
    from sglang.srt.layers.moe.utils import get_moe_runner_backend

    config = runner.model_config
    hf = config.hf_config
    backend = get_moe_runner_backend()
    return (
        config.dtype == torch.bfloat16
        and torch.device(runner.device).type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_device_capability(runner.device) == (9, 0)
        and hf.hidden_size == 1536
        and getattr(hf, "moe_intermediate_size", None) == 512
        and getattr(hf, "num_experts", None) == 128
        and getattr(hf, "num_experts_per_tok", None) == 8
        and getattr(runner.model, "num_fused_shared_experts", None) == 0
        and (backend.is_auto() or backend.is_triton())
    )


def clover_moe_tile_scope(enabled, width):
    if not enabled or width not in (8, 16, 32):
        return nullcontext()
    from sglang.srt.layers.moe.moe_runner.triton_utils import (
        get_config,
        override_config,
    )

    if get_config() is not None:
        return nullcontext()
    # Only short Clover blocks use this tile. Respect the caller's override.
    return override_config(
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1}
    )

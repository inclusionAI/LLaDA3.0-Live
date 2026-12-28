"""Conservative single-GPU LLaDA-Live Clover configuration."""

from sglang.srt.arg_groups.overrides import (
    declare_resolution,
    model_config_of,
    resolving_view,
)
from sglang.srt.configs.llada_live_contract import validate_bikda_block_size
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase


def configure_clover(server_args):
    cfg = resolving_view(server_args)
    model = model_config_of(server_args).hf_config
    if model.architectures != ["LLaDA3LiveForConditionalGeneration"]:
        raise ValueError("CLOVER requires a LLaDA-Live BiKDA checkpoint")
    if any(
        getattr(cfg, name) != 1 for name in ("tp_size", "pp_size", "dp_size", "ep_size")
    ):
        raise ValueError("LLaDA-Live Clover requires TP1/PP1/DP1/EP1")
    if (
        cfg.speculative_draft_model_path
        or cfg.dllm_algorithm
        or cfg.speculative_adaptive
    ):
        raise ValueError("CLOVER uses a shared model and fixed-width self-speculation")
    if (
        cfg.enable_linear_replayssm
        or cfg.enable_linear_replayssm_spec
        or cfg.enable_mis
    ):
        raise ValueError(
            "CLOVER preview currently requires a materialized recurrent state"
        )
    if cfg.quantization or cfg.enable_lora:
        raise ValueError("LLaDA-Live Clover requires unquantized weights")
    if cfg.max_running_requests not in (None, 1):
        # Streaming sessions retain request rows between turns. Reserve rows
        # independently of active execution; one verified block per active request.
        if not (
            cfg.enable_streaming_session
            and cfg.pp_max_micro_batch_size in (1, 2, 3, 4)
            and type(cfg.max_running_requests) is int
            and cfg.max_running_requests > 1
        ):
            raise ValueError(
                "LLaDA-Live Clover supports up to four concurrent streaming requests"
            )
    block_size = model.clover_config.get("block_size")
    validate_bikda_block_size(block_size)
    width = cfg.speculative_num_draft_tokens
    if width is None:
        width = block_size
    verify_width = cfg.speculative_clover_verify_width
    if verify_width is None:
        verify_width = width
    if type(width) is not int or width != block_size:
        raise ValueError(
            f"BiKDA proposal width {width} must match checkpoint block_size={block_size}"
        )
    if type(verify_width) is not int or not 1 <= verify_width <= width:
        raise ValueError(f"BiKDA verify width must be an integer in [1, {width}]")
    graph = cfg.cuda_graph_config
    mode = cfg.speculative_clover_cuda_graph
    if mode is None:
        explicit = (Phase.DECODE, "backend") in server_args._cuda_graph_config_locked
        mode = (
            "both" if explicit and graph.decode.backend == Backend.FULL else "disabled"
        )
    graph = with_phase(graph, Phase.DECODE, backend=Backend.DISABLED)
    graph = with_phase(graph, Phase.PREFILL, backend=Backend.DISABLED)
    declare_resolution(
        server_args,
        "CLOVER",
        cuda_graph_config=graph,
        speculative_clover_cuda_graph=mode,
        speculative_clover_verify_width=verify_width,
        speculative_num_draft_tokens=width,
        speculative_num_steps=1,
        speculative_eagle_topk=1,
        disable_overlap_schedule=True,
        enable_mixed_chunk=False,
        disable_radix_cache=True,
        max_running_requests=cfg.max_running_requests or 1,
        enable_deterministic_inference=True,
        attention_backend="triton",
        linear_attn_decode_backend="triton",
        linear_attn_prefill_backend="triton",
        linear_attn_verify_backend="triton",
        cuda_graph_backend_decode="disabled",
        cuda_graph_backend_prefill="disabled",
    )


def validate_clover_request(req, *, allow_sampling=False):
    sp = req.sampling_params
    if getattr(sp, "min_new_tokens", 0) != 0:
        return "CLOVER requires min_new_tokens=0"
    # SamplingParams canonicalizes temperature=0 to temperature=1, top_k=1.
    if (
        not allow_sampling
        and sp.temperature != 0
        and not (sp.temperature == 1 and getattr(sp, "top_k", None) == 1)
    ):
        return "CLOVER supports exact greedy only (temperature=0)"
    if allow_sampling and getattr(sp, "min_p", 0) != 0:
        return "CLOVER does not support min_p"
    for name, default in (
        ("presence_penalty", 0),
        ("frequency_penalty", 0),
        ("repetition_penalty", 1),
    ):
        if getattr(sp, name) != default:
            return "CLOVER requires penalties to be disabled"
    for name in ("json_schema", "regex", "ebnf", "structural_tag", "logit_bias"):
        if getattr(sp, name, None):
            return f"CLOVER does not support {name}"
    if req.return_logprob or getattr(req, "custom_logit_processor", None):
        return "CLOVER does not support logprobs or custom logits processors"
    return None

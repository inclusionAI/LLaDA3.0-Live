# SPDX-License-Identifier: Apache-2.0
"""LLaDA-Live Clover: one read-only preview and native causal verify per round.

Adapted to this workspace's KV-index API from WilliamZR/sglang's Clover
worker at 2243dc6edb416073b60be0765904cabae9eb61cf. Supports greedy and rejection sampling.
"""

import os

import torch

from sglang.kernels.ops.attention.clover_kda import clover_exact_accept
from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from sglang.srt.layers.attention.clover_mla_backend import CloverMLATritonBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.clover_kda_backend import CloverKDAAttnBackend
from sglang.srt.layers.moe.clover import (
    clover_moe_tile_scope,
    supports_clover_tuned_moe,
)
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.clover_info import CloverDraftInput, CloverVerifyInput
from sglang.srt.speculative.spec_utils import commit_mamba_states_after_verify


class CloverWorker(BaseSpecWorker):
    def __init__(self, server_args, gpu_id, nccl_port, target_worker, ps=None):
        super().__init__()
        self._target_worker, self._draft_worker = target_worker, None
        self.model_runner = target_worker.model_runner
        self.device = target_worker.device
        self.block_size = get_spec().speculative_num_draft_tokens
        self.verify_width = self.block_size
        self.use_tuned_moe = False
        self.speculative_num_draft_tokens = self.block_size
        self.mask_id = self.model_runner.model_config.hf_config.mask_token_id
        self.adaptive_controller = None
        self.clover_graphs = None
        self.warmed_phases = set()
        self.preview_replayed = self.verify_replayed = False
        self.duplex_rejection = os.environ.get("DUPLEX_CLOVER_SAMPLING") == "rejection"

    def alloc_memory_pool(self, **kwargs):
        self.req_to_token_pool, self.token_to_kv_pool_allocator = (
            self.target_worker.get_memory_pool()
        )
        self.offsets = torch.arange(self.block_size, device=self.device)

    def init_attention_backends(self):
        self.verify_width = get_spec().speculative_clover_verify_width
        if get_spec().speculative_clover_tuned_moe:
            if not supports_clover_tuned_moe(self.model_runner):
                raise ValueError(
                    "Clover tuned MoE requires SM90 BF16 LLaDA3.0-Live with unfused "
                    "shared experts and the auto or triton MoE runner"
                )
            self.use_tuned_moe = True
        target = self.model_runner.attn_backend
        draft_full = CloverMLATritonBackend(self.model_runner, self.block_size)
        # Each phase owns its metadata. Verify always sees a causal prefix.
        verify_full = CloverMLATritonBackend(self.model_runner, self.block_size)
        target.full_attn_backend = verify_full
        target.attn_backend_list = [verify_full, target.linear_attn_backend]
        self.draft_backend = HybridLinearAttnBackend(
            draft_full,
            CloverKDAAttnBackend(self.model_runner),
            self.model_runner.model_config.hf_config.full_attention_layer_ids,
        )

    def _moe_tile_scope(self, width):
        return clover_moe_tile_scope(self.use_tuned_moe, width)

    def init_cuda_graphs(self):
        self.phase_graph_mode = get_spec().speculative_clover_cuda_graph
        if self.phase_graph_mode not in (None, "disabled"):
            from sglang.srt.speculative.clover_graph import BlockSpecCudaGraphs

            if (
                torch.device(self.device).type != "cuda"
                or torch.version.hip is not None
            ):
                raise ValueError("LLaDA-Live Clover phase graphs require NVIDIA CUDA")
            # The first real forward warms each phase. Preview writes provisional
            # KV and verify writes per-token scratch. Only acceptance commits state.
            self.clover_graphs = BlockSpecCudaGraphs(self.model_runner)

    def _phase_graph(self, phase, batch, backend):
        if self.clover_graphs is None or self.phase_graph_mode not in (phase, "both"):
            return None
        key = (phase, batch.batch_size)
        if key not in self.warmed_phases:
            self.warmed_phases.add(key)
            return None
        return self.clover_graphs.run(
            phase,
            batch,
            backend,
            lambda fb: self._clover_graph_body(phase, fb),
        )

    def _clover_graph_body(self, phase, fb):
        output = self.model_runner.model(fb.input_ids, fb.positions, fb)
        if phase == "preview":
            return self._proposal_tokens(output, fb)
        candidates = fb.input_ids.view(fb.batch_size, -1)
        logits = output.next_token_logits.view(*candidates.shape, -1)
        valid = torch.isfinite(logits.max(-1).values).all()
        accepted = clover_exact_accept(logits, candidates)
        return output, valid, accepted

    def _preview_batch(self, batch, block, positions, cache_loc):
        bs, width = block.shape
        prefix, prefix_cpu = batch.seq_lens, batch.seq_lens_cpu
        fb = ForwardBatch(
            forward_mode=ForwardMode.DLLM_EXTEND,
            batch_size=bs,
            input_ids=block.reshape(-1),
            req_pool_indices=batch.req_pool_indices,
            seq_lens=prefix + width,
            seq_lens_cpu=prefix_cpu + width,
            orig_seq_lens=prefix + width,
            seq_lens_sum=int(prefix_cpu.sum()) + bs * width,
            out_cache_loc=cache_loc,
            positions=positions,
            extend_num_tokens=bs * width,
            extend_seq_lens=torch.full(
                (bs,), width, dtype=torch.int32, device=self.device
            ),
            extend_prefix_lens=prefix,
            extend_start_loc=torch.arange(bs, dtype=torch.int32, device=self.device)
            * width,
            extend_seq_lens_cpu=[width] * bs,
            extend_prefix_lens_cpu=prefix_cpu.tolist(),
            sampling_info=batch.sampling_info,
            spec_algorithm=batch.spec_algorithm,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )
        fb.clover_preview = True
        fb.dllm_force_bidir_mask = True
        fb.dllm_num_clean = [0] * bs
        return fb

    def _draft(self, fb):
        with forward_context(ForwardContext(attn_backend=self.draft_backend)):
            candidates = self._phase_graph("preview", fb, self.draft_backend)
            self.preview_replayed = candidates is not None
            if self.preview_replayed:
                return candidates.clone()
            self.draft_backend.init_forward_metadata(fb)
            output = self.model_runner.model(fb.input_ids, fb.positions, fb)
        return self._proposal_tokens(output, fb)

    def _proposal_tokens(self, output, fb):
        if self.duplex_rejection:
            return output.full_logits.view(fb.batch_size, self.block_size, -1)
        candidates = output.full_logits.view(fb.batch_size, self.block_size, -1).argmax(
            -1
        )
        candidates[:, 0].copy_(fb.input_ids.view(fb.batch_size, self.block_size)[:, 0])
        return candidates

    def _verify(self, forward_batch):
        values = self._phase_graph(
            "verify", forward_batch, self.model_runner.attn_backend
        )
        self.verify_replayed = values is not None
        if self.verify_replayed:
            output, self._valid_logits, self._graph_acceptance = values
            return GenerationBatchResult(logits_output=output, can_run_cuda_graph=True)
        return self.target_worker.forward_batch_generation(
            None, forward_batch=forward_batch, is_verify=True
        )

    def _accept(self, logits, candidates):
        valid = (
            self._valid_logits
            if self.verify_replayed
            else torch.isfinite(logits.max(-1).values).all()
        )
        if not valid:
            raise ValueError("Clover verifier produced invalid logits")
        if self.verify_replayed:
            accepted, bonus, emitted = self._graph_acceptance
            # The scheduler owns its returned tokens across subsequent replays.
            return accepted, bonus, emitted.clone()
        return clover_exact_accept(logits, candidates)

    @torch.no_grad()
    def forward_batch_generation(self, batch, on_publish=None, pp_proxy_tensors=None):
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            result = self.target_worker.forward_batch_generation(
                batch, pp_proxy_tensors=pp_proxy_tensors
            )
            result.new_seq_lens = batch.seq_lens
            result.next_draft_input = CloverDraftInput.from_tokens(
                result.next_token_ids, result.new_seq_lens
            )
            if on_publish is not None:
                on_publish(result.new_seq_lens)
            return result
        bs, width = batch.batch_size(), self.block_size
        if bs == 0:
            empty = torch.empty(0, dtype=torch.int64, device=self.device)
            return GenerationBatchResult(
                next_token_ids=empty,
                accept_lens=empty.to(torch.int32),
                new_seq_lens=empty,
                next_draft_input=CloverDraftInput.from_tokens(empty, empty),
                speculative_num_draft_tokens=self.verify_width,
            )
        if bs > 4:
            raise ValueError("CLOVER supports at most four active rows")
        if not isinstance(batch.spec_info, CloverDraftInput):
            raise RuntimeError("CLOVER requires pending tokens from prefill")
        prefix = batch.seq_lens
        cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=self.req_to_token_pool.req_to_token,
            start_offset=prefix,
            end_offset=prefix + width,
            batch_size=bs,
            draft_token_num=width,
            device=self.device,
        )
        positions = (prefix[:, None] + self.offsets).reshape(-1)
        block = torch.full(
            (bs, width), self.mask_id, dtype=torch.int64, device=self.device
        )
        block[:, 0].copy_(batch.spec_info.bonus_tokens)
        with self._moe_tile_scope(width):
            candidates = self._draft(
                self._preview_batch(batch, block, positions, cache_loc)
            )
        sampling = []
        if self.duplex_rejection:
            from duplex_live.clover_sampling import RejectionRound

            rows = []
            for i, req in enumerate(batch.reqs):
                policy = req.sampling_params.custom_params or {}
                draft = candidates[i : i + 1]
                if policy.get("duplex_rejection"):
                    sampler = RejectionRound(req, draft, block[i, 0], self.verify_width)
                    rows.append(sampler.candidates)
                else:
                    sampler = None
                    row = draft[:, : self.verify_width].argmax(-1)
                    row[:, 0].copy_(block[i, 0])
                    rows.append(row)
                sampling.append(sampler)
            candidates = torch.cat(rows)
        # Keep the trained bidirectional proposal window and verify only its
        # leading inputs. Each row retains its own physical KV addresses.
        if self.verify_width < width:
            width = self.verify_width
            candidates = candidates[:, :width].contiguous()
            positions = positions.view(bs, self.block_size)[:, :width].reshape(-1)
            cache_loc = cache_loc.view(bs, self.block_size)[:, :width].reshape(-1)
        verify = CloverVerifyInput(
            draft_token=candidates.reshape(-1),
            positions=positions,
            draft_token_num=width,
            live_seq_lens_cpu=batch.seq_lens_cpu.clone(),
        )
        batch.out_cache_loc = cache_loc
        cpu_lens, lengths_sum = batch.seq_lens_cpu, batch.seq_lens_sum
        try:
            batch.seq_lens_cpu = cpu_lens + width
            batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            verify_fb, _ = verify.prepare_for_verify(batch, self.target_worker)
        finally:
            batch.seq_lens_cpu, batch.seq_lens_sum = cpu_lens, lengths_sum
        with self._moe_tile_scope(width):
            result = self._verify(verify_fb)
        logits = result.logits_output.next_token_logits.view(bs, width, -1)
        if any(sampling):
            results = [
                sampler.verify(logits[i : i + 1])
                if sampler
                else clover_exact_accept(logits[i : i + 1], candidates[i : i + 1])
                for i, sampler in enumerate(sampling)
            ]
            accepted, bonus, emitted = (torch.cat(parts) for parts in zip(*results))
        else:
            accepted, bonus, emitted = self._accept(logits, candidates)
        if not all(sampling) or not sampling:
            # The scheduler trims returned text at EOS, but it cannot undo a
            # KDA state already committed here. Keep the last emitted token
            # pending just as the AR scheduler does, including early stops.
            limits = [
                req.sampling_params.max_new_tokens - len(req.output_ids)
                for req in batch.reqs
            ]
            eos = self.model_runner.model.config.eos_token_id
            stop = emitted == eos
            for i, req in enumerate(batch.reqs):
                for token in req.sampling_params.stop_token_ids or ():
                    if token != eos:
                        stop[i] |= emitted[i] == token
            first_stop = torch.where(stop, self.offsets[:width], width).amin(1)
            accepted = accepted.minimum(first_stop.int()).minimum(
                accepted.new_tensor(limits) - 1
            )
            bonus = emitted.gather(1, accepted.long()[:, None]).flatten()
        accept_lens = accepted + 1
        accept_indices = torch.arange(
            bs * width, dtype=torch.int32, device=self.device
        ).view(bs, width)
        commit_mamba_states_after_verify(
            self.target_worker, batch, accept_lens, accept_indices, width
        )
        new_seq_lens = prefix + accept_lens
        if on_publish is not None:
            on_publish(new_seq_lens)
        batch.forward_mode = ForwardMode.DECODE
        return GenerationBatchResult(
            logits_output=result.logits_output,
            next_token_ids=emitted.reshape(-1),
            accept_lens=accept_lens,
            new_seq_lens=new_seq_lens,
            next_draft_input=CloverDraftInput.from_tokens(bonus, new_seq_lens),
            speculative_num_draft_tokens=width,
            can_run_cuda_graph=self.preview_replayed and self.verify_replayed,
        )

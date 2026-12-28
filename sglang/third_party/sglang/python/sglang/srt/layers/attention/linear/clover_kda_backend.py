"""LLaDA-Live Clover preview on KDA's native persistent state pools."""

from sglang.kernels.ops.attention.clover_kda import clover_conv_preview
from sglang.kernels.ops.attention.llada_hybrid_bidir_kda import (
    llada_hybrid_bidir_kda_preview,
)
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend


class CloverKDAAttnBackend(KDAAttnBackend):
    def forward_extend(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
        if not getattr(forward_batch, "clover_preview", False):
            return super().forward_extend(
                layer, forward_batch, mixed_qkv, a, b, **kwargs
            )
        if not hasattr(layer, "clover_params"):
            raise RuntimeError("Clover preview requires all trained Clover parameters")
        width = forward_batch.extend_seq_lens_cpu[0]
        bs = forward_batch.batch_size
        if forward_batch.extend_seq_lens_cpu != [width] * bs:
            raise ValueError("Clover eager preview requires uniform block widths")
        cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        slots = self.forward_metadata.mamba_cache_indices[:bs].long()
        params = layer.clover_params
        packed = clover_conv_preview(
            mixed_qkv.reshape(bs, width, -1),
            cache.conv[0].index_select(0, slots),
            layer.conv_weights,
            params.qkv_conv1d_right.weight.squeeze(1),
            layer.bias,
        )
        q, k, v = packed.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        q = q.reshape(bs, width, layer.num_q_heads, layer.head_q_dim)
        k = k.reshape(bs, width, layer.num_k_heads, layer.head_k_dim)
        v = v.reshape(bs, width, layer.num_v_heads, layer.head_v_dim)
        result = llada_hybrid_bidir_kda_preview(
            q,
            k,
            v,
            a,
            b,
            cache.temporal,
            slots,
            layer.A_log,
            layer.dt_bias,
            layer.lower_bound,
        )
        return result.reshape(1, bs * width, layer.num_v_heads, layer.head_v_dim)

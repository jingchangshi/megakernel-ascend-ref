from __future__ import annotations

import torch
import torch.nn as nn

from blockrt.models.glm_5_2.model_args import ForwardBatchInfo

ops = torch.ops.mk_ascendc

# ACL_FORMAT_FRACTAL_NZ = 29
_NZ_FORMAT = 29


def _to_nz(weight: torch.Tensor) -> torch.Tensor:
    return torch.ops.npu.npu_format_cast(weight, _NZ_FORMAT)


class DSAIndexer(nn.Module):
    """Dynamic Sparse Attention indexer (quant_lightning_indexer)。

    作为 ``MLAAttention`` 的成员, 在 ``forward`` 中被调用以产出
    ``topk_indices``。

    Full indexer 层跑完整流程; shared 层 (``is_skip_topK=True``) 直接
    复用 ``prev_topk_indices``。
    """

    def __init__(
        self,
        weights_dict: dict,
        layer_id: int,
        hidden_size: int,
        q_lora_rank: int,
        index_n_heads: int,
        index_head_dim: int,
        qk_rope_head_dim: int,
        index_topk: int,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = hidden_size
        self.q_lora_rank = q_lora_rank
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.index_topk = index_topk

        p = f"model.layers.{layer_id}.self_attn.indexer."

        self.wq_b = _to_nz(weights_dict[f"{p}wq_b.weight"])
        self.wq_b_scale = weights_dict[f"{p}wq_b.weight_scale"]

        self.wk = _to_nz(weights_dict[f"{p}wk.weight"])
        self.weights_proj = _to_nz(weights_dict[f"{p}weights_proj.weight"])

        self.k_norm_weight = weights_dict[f"{p}k_norm.weight"]
        self.k_norm_bias = weights_dict[f"{p}k_norm.bias"]

    def forward(
        self,
        forward_batch_info: ForwardBatchInfo,
        hidden_states: torch.Tensor,
        q_lora_output: torch.Tensor,
        q_scale: torch.Tensor,
        index_k_buffer: torch.Tensor,
        index_k_scale_buffer: torch.Tensor,
        prev_topk_indices: torch.Tensor | None = None,
        is_skip_topK: bool = True,
    ) -> torch.Tensor:
        """Returns ``topk_indices`` ``[BS, 1, index_topk]`` dtype int32。"""
        if is_skip_topK:
            if prev_topk_indices is None:
                raise RuntimeError(
                    "DSAIndexer (shared): prev_topk_indices is None.")
            return prev_topk_indices

        index_cos_sin_cache = forward_batch_info.index_cos_sin_cache
        slot_mapping = forward_batch_info.slot_mapping

        idx_q = ops.matmul_mxfp8(
            q_lora_output, self.wq_b, q_scale, self.wq_b_scale)

        idx_q = ops.reshape(idx_q)
        idx_q = ops.matmul(idx_q, index_cos_sin_cache)

        idx_q, idx_q_scale, _ = ops.dynamic_quant(idx_q)

        idx_k = ops.matmul(hidden_states, self.wk)

        idx_k = ops.cast(idx_k, torch.float32)
        idx_k, _, _ = ops.layernorm_with_bias(
            idx_k, self.index_head_dim, self.k_norm_weight, self.k_norm_bias)
        idx_k = ops.cast(idx_k, torch.bfloat16)

        idx_k = ops.matmul(idx_k, index_cos_sin_cache)
        idx_k, idx_k_scale, _ = ops.dynamic_quant(idx_k)

        ops.scatter_nd_update(index_k_buffer, slot_mapping, idx_k)
        ops.scatter_nd_update(index_k_scale_buffer, slot_mapping, idx_k_scale)

        weights = ops.matmul(hidden_states, self.weights_proj)

        topk_indices = ops.quant_lightning_indexer(
            idx_q,
            index_k_buffer,
            weights,
            idx_q_scale,
            index_k_scale_buffer,
            forward_batch_info.q_seq_len,
            forward_batch_info.kv_seq_len,
            forward_batch_info.block_tables,
            self.index_topk,
        )
        return topk_indices

    def extra_repr(self) -> str:
        return (
            f"index_n_heads={self.index_n_heads}, "
            f"index_head_dim={self.index_head_dim}, "
            f"index_topk={self.index_topk}"
        )


class MLAAttention(nn.Module):
    """GLM-5.2 Multi-head Latent Attention (MLA start → o_proj end)。

    内含 ``DSAIndexer`` 成员 (``self.indexer``), 在 ``forward`` 中调用
    以产出 ``topk_indices``。

    Pipeline::
        dynamic_mx_quant → q_a_proj → q_a_norm → q_b_proj
        → matmul_rope (吸收 w_kc + RoPE) → sparse_query
        → kv_a_proj → rms_norm_rope_scatter (写 KV cache)
        → self.indexer(...) → topk_indices
        → kv_quant_sparse_flash_attention → w_vc (V 逆变换)
        → dynamic_mx_quant → o_proj → all_reduce
    """

    def __init__(
        self,
        weights_dict: dict,
        layer_id: int,
        hidden_size: int,
        num_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        index_n_heads: int,
        index_head_dim: int,
        index_topk: int,
        index_topk_freq: int,
        index_skip_topk_offset: int,
        world_size: int = 1,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.kv_a_dim = kv_lora_rank + qk_rope_head_dim
        self.index_topk_freq = index_topk_freq
        self.index_skip_topk_offset = index_skip_topk_offset
        self.world_size = world_size
        self.variance_epsilon = eps

        # ── 从 weights_dict 按 HF 命名拉取权重 ──
        p = f"model.layers.{layer_id}.self_attn."

        # ── Q low-rank path ──
        self.q_a_proj = _to_nz(weights_dict[f"{p}q_a_proj.weight"])
        self.q_a_proj_scale = weights_dict[f"{p}q_a_proj.weight_scale"]
        self.q_b_proj = _to_nz(weights_dict[f"{p}q_b_proj.weight"])
        self.q_b_proj_scale = weights_dict[f"{p}q_b_proj.weight_scale"]
        self.q_a_layernorm = weights_dict[f"{p}q_a_layernorm.weight"]

        # ── KV low-rank path ──
        self.kv_a_proj_with_mqa = _to_nz(weights_dict[f"{p}kv_a_proj_with_mqa.weight"])
        self.kv_a_proj_with_mqa_scale = weights_dict[f"{p}kv_a_proj_with_mqa.weight_scale"]
        self.kv_a_layernorm = weights_dict[f"{p}kv_a_layernorm.weight"]

        # kv_b_proj: 拆分成 w_kc (Q 吸收) + w_vc (V 逆变换)
        #   checkpoint: [H*(Dn+Dv), Lkv] → unflatten → [H, Dn+Dv, Lkv]
        #   split → w_kc [H, Dn, Lkv] + w_vc [H, Dv, Lkv]
        kv_b_proj_weight = weights_dict[f"{p}kv_b_proj.weight"]
        w_kc, w_vc = kv_b_proj_weight.unflatten(
            0, (-1, qk_nope_head_dim + v_head_dim)
        ).split([qk_nope_head_dim, v_head_dim], dim=1)
        self.w_kc = _to_nz(w_kc.transpose(1, 2).contiguous().transpose(1, 2))
        self.w_vc = _to_nz(w_vc.contiguous().transpose(1, 2).contiguous())

        # ── O projection ──
        self.o_proj = _to_nz(weights_dict[f"{p}o_proj.weight"])
        self.o_proj_scale = weights_dict[f"{p}o_proj.weight_scale"]

        self.indexer = DSAIndexer(
            weights_dict=weights_dict,
            layer_id=layer_id,
            hidden_size=hidden_size,
            q_lora_rank=q_lora_rank,
            index_n_heads=index_n_heads,
            index_head_dim=index_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            index_topk=index_topk,
        )

    def dsa_layer_skips_topk(self, layer_id: int) -> bool:
        return max(layer_id - self.index_skip_topk_offset + 1, 0) % self.index_topk_freq != 0

    def prepare_attn(
        self,
        forward_batch_info: ForwardBatchInfo,
        hidden_states: torch.Tensor,
        mla_cos_cache: torch.Tensor,
        mla_sin_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Q/KV 投影 + Q 吸收 + RoPE + 写 KV cache。

        Returns: ``(scale, q_a_normed_out, q_out)``
            scale          : fp8(e8m0) activation scale (indexer 用)
            q_a_normed_out : fp8(e4m3) Q latent (indexer 用)
            q_out          : bf16 [BS, Hl, Dkv] (稀疏注意力用)
        """
        x, scale = ops.dynamic_mx_quant(hidden_states)

        q_a_proj_out = ops.matmul_mxfp8(
            x, self.q_a_proj, scale, self.q_a_proj_scale)

        q_a_normed_out, q_a_normed_scale = ops.rms_norm_dynamic_mxfp8(
            q_a_proj_out, self.q_a_layernorm, self.variance_epsilon)

        q_b_proj_out = ops.matmul_mxfp8(
            q_a_normed_out, self.q_b_proj, q_a_normed_scale, self.q_b_proj_scale)

        # 5. matmul_rope: 吸收 w_kc (Q 吸收) + RoPE (融合算子)
        #    q_b_proj_out → split nope [BS, H, Dn] + rope [BS, H, Dr]
        #    nope @ w_kc → [BS, H, Lkv]
        #    rope RoPE → [BS, H, Dr]
        #    concat → [BS, 1, H, Dkv]
        q_out = ops.matmul_rope(q_b_proj_out, self.w_kc, mla_sin_cache, mla_cos_cache)
        q_out = ops.reshape(q_out)  # [BS, 1, H, Dkv] → [BS, H, Dkv]

        kv_a_out = ops.matmul_mxfp8(
            x, self.kv_a_proj_with_mqa, scale, self.kv_a_proj_with_mqa_scale)

        ops.rms_norm_rope_scatter(
            kv_a_out,
            self.kv_a_layernorm,
            mla_sin_cache,
            mla_cos_cache,
            forward_batch_info.k_cache,
            forward_batch_info.slot_mapping,
        )

        return scale, q_a_normed_out, q_out

    def forward(
        self,
        forward_batch_info: ForwardBatchInfo,
        hidden_states: torch.Tensor,
        mla_cos_cache: torch.Tensor,
        mla_sin_cache: torch.Tensor,
        index_k_buffer: torch.Tensor,
        index_k_scale_buffer: torch.Tensor,
        prev_topk_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale, q_a_normed_out, q_out = self.prepare_attn(
            forward_batch_info, hidden_states, mla_cos_cache, mla_sin_cache)

        is_skip_topK = self.dsa_layer_skips_topk(self.layer_id)
        topk_indices = self.indexer(
            forward_batch_info,
            hidden_states,
            q_a_normed_out,
            scale,
            index_k_buffer,
            index_k_scale_buffer,
            prev_topk_indices=prev_topk_indices,
            is_skip_topK=is_skip_topK,
        )
        next_skip_topk = self.dsa_layer_skips_topk(self.layer_id + 1)
        prev_topk_indices = topk_indices if (next_skip_topk or is_skip_topK) else None

        attn_output = ops.kv_quant_sparse_flash_attention(
            q_out,
            forward_batch_info.k_cache,
            forward_batch_info.v_cache,
            topk_indices,
            forward_batch_info.block_tables,
            forward_batch_info.q_seq_len,
            forward_batch_info.kv_seq_len,
        )

        attn_mm_output = ops.matmul(attn_output, self.w_vc)

        attn_mm_fp8_out, attn_mm_fp8_scale = ops.dynamic_mx_quant(attn_mm_output)
        o_output = ops.matmul_mxfp8(
            attn_mm_fp8_out, self.o_proj, attn_mm_fp8_scale, self.o_proj_scale)

        if self.world_size > 1:
            o_output = ops.all_reduce_v2(o_output)

        return o_output, prev_topk_indices

    def extra_repr(self) -> str:
        return (
            f"num_heads={self.num_heads}, "
            f"q_lora_rank={self.q_lora_rank}, "
            f"kv_lora_rank={self.kv_lora_rank}, "
            f"qk_nope_head_dim={self.qk_nope_head_dim}, "
            f"qk_rope_head_dim={self.qk_rope_head_dim}, "
            f"v_head_dim={self.v_head_dim}"
        )

from __future__ import annotations

import torch
import torch.nn as nn
import torch.distributed as dist

from blockrt.models.glm_5_2.model_args import ForwardBatchInfo, ModelArgsGLM5

ops = torch.ops.mk_ascendc

# ACL_FORMAT_FRACTAL_NZ = 29
_NZ_FORMAT = 29


def _to_nz(weight: torch.Tensor) -> torch.Tensor:
    return torch.ops.npu.npu_format_cast(weight, _NZ_FORMAT)


class MxFp8Linear(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim, dtype=dtype))
        self.weight_scale = nn.Parameter(torch.empty(0, dtype=dtype))

    def post_load(self):
        if self.weight.numel() > 0:
            self.weight = nn.Parameter(_to_nz(self.weight.data))

    def forward(self, x: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        return ops.matmul_mxfp8(x, self.weight, x_scale, self.weight_scale)

    def extra_repr(self) -> str:
        return f"in_dim={self.in_dim}, out_dim={self.out_dim}"


class Linear(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        major: str = "row",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.major = major
        if major == "row":
            self.weight = nn.Parameter(
                torch.empty(in_dim, out_dim, dtype=dtype)
            )
        else:
            self.weight = nn.Parameter(
                torch.empty(out_dim, in_dim, dtype=dtype)
            )

    def post_load(self):
        if self.weight.numel() > 0:
            self.weight = nn.Parameter(_to_nz(self.weight.data))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ops.matmul(x, self.weight)

    def extra_repr(self) -> str:
        return (
            f"in_dim={self.in_dim}, out_dim={self.out_dim}, "
            f"major={self.major}, apply_nz={self._apply_nz}"
        )


class RMSNormDynamicMxFp8(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=dtype))

    def post_load(self):
        pass

    def forward(
        self, x: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return ops.rms_norm_dynamic_mxfp8(x, self.weight)


class RMSNormRopeScatter(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=dtype))

    def post_load(self):
        pass

    def forward(
        self,
        x: torch.Tensor,
        sin_cache: torch.Tensor,
        cos_cache: torch.Tensor,
        k_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ):
        ops.rms_norm_rope_scatter(
            x, self.weight, sin_cache, cos_cache, k_cache, slot_mapping
        )


class LayerNorm(nn.Module):
    def __init__(
        self,
        normalized_shape: int,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.weight = nn.Parameter(torch.empty(normalized_shape, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(normalized_shape, dtype=dtype))

    def post_load(self):
        pass

    def forward(
        self, x: torch.Tensor, normalized_shape: int
    ) -> torch.Tensor:
        x = ops.cast(x, torch.float32)
        x, _, _ = ops.layernorm_with_bias(
            x, normalized_shape, self.weight, self.bias
        )
        return ops.cast(x, torch.bfloat16)


class DSAIndexer(nn.Module):
    """Dynamic Sparse Attention indexer (quant_lightning_indexer)。

    作为 ``Glm52Attention`` 的成员, 在 ``forward`` 中被调用以产出
    ``topk_indices``。

    Full indexer 层跑完整流程; shared 层 (``is_skip_topK=True``) 直接
    复用 ``prev_topk_indices``。

    Args:
        model_args: Model configuration.
        layer_id: int.
        prefix: Full HF key path (e.g. ``model.layers.0.self_attn.indexer``).
    """

    def __init__(
        self,
        model_args: ModelArgsGLM5,
        layer_id: int,
        prefix: str = "",
    ):
        super().__init__()
        self.prefix = prefix
        self.layer_id = layer_id
        self.hidden_size = model_args.hidden_size
        self.q_lora_rank = model_args.q_lora_rank
        self.index_n_heads = model_args.index_n_heads
        self.index_head_dim = model_args.index_head_dim
        self.qk_rope_head_dim = model_args.qk_rope_head_dim
        self.index_topk = model_args.index_topk

        # wq_b: q_lora_rank → index_n_heads * index_head_dim
        self.wq_b = MxFp8Linear(
            in_dim=self.q_lora_rank,
            out_dim=self.index_n_heads * self.index_head_dim,
        )
        # wk: hidden_size → index_head_dim
        self.wk = Linear(
            in_dim=self.hidden_size,
            out_dim=self.index_head_dim,
        )
        # weights_proj: hidden_size → index_n_heads
        self.weights_proj = Linear(
            in_dim=self.hidden_size,
            out_dim=self.index_n_heads,
        )
        # k_norm: layernorm over index_head_dim
        self.k_norm = LayerNorm(normalized_shape=self.index_head_dim)

    def post_load(self):
        """NZ-convert weights after ``load_state_dict``."""
        self.wq_b.post_load()

    def forward(
        self,
        forward_batch_info: ForwardBatchInfo,
        hidden_state: torch.Tensor,
        q_lora_output: torch.Tensor,
        q_scale: torch.Tensor,
        prev_topk_indices: torch.Tensor | None = None,
        is_skip_topK: bool = True,
    ) -> torch.Tensor:
        """Returns ``topk_indices`` ``[BS, 1, index_topk]`` dtype int32。"""
        if is_skip_topK:
            if prev_topk_indices is None:
                raise RuntimeError(
                    "DSAIndexer (shared): prev_topk_indices is None."
                )
            return prev_topk_indices

        index_cos_sin_cache = forward_batch_info.index_cos_sin_cache
        slot_mapping = forward_batch_info.slot_mapping
        index_k_buffer = forward_batch_info.index_k_buffer
        index_k_scale_buffer = forward_batch_info.index_k_scale_buffer

        idx_q = self.wq_b(q_lora_output, q_scale)

        idx_q = ops.reshape(idx_q)
        idx_q = ops.matmul(idx_q, index_cos_sin_cache)

        idx_q, idx_q_scale, _ = ops.dynamic_quant(idx_q)

        idx_k = self.wk(hidden_state)

        idx_k = self.k_norm(idx_k, self.index_head_dim)

        idx_k = ops.matmul(idx_k, index_cos_sin_cache)
        idx_k, idx_k_scale, _ = ops.dynamic_quant(idx_k)

        ops.scatter_nd_update(index_k_buffer, slot_mapping, idx_k)
        ops.scatter_nd_update(index_k_scale_buffer, slot_mapping, idx_k_scale)

        weights = self.weights_proj(hidden_state)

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
            3,
        )
        return topk_indices

    def extra_repr(self) -> str:
        return (
            f"index_n_heads={self.index_n_heads}, "
            f"index_head_dim={self.index_head_dim}, "
            f"index_topk={self.index_topk}"
        )


class Glm52Attention(nn.Module):
    """Multi-head Latent Attention (MLA) with Dynamic Sparse Attention indexer.

    内含 ``DSAIndexer`` 成员 (``self.indexer``), 在 ``forward`` 中调用
    以产出 ``topk_indices``。

    Args:
        model_args: Model configuration.
        layer_id: int.
        prefix: Full HF key path (e.g. ``model.layers.0.self_attn``).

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
        model_args: ModelArgsGLM5,
        layer_id: int,
        prefix: str = "",
    ):
        super().__init__()
        self.prefix = prefix
        self.layer_id = layer_id
        self.hidden_size = model_args.hidden_size
        self.num_heads = model_args.num_attention_heads
        self.q_lora_rank = model_args.q_lora_rank
        self.kv_lora_rank = model_args.kv_lora_rank
        self.qk_head_dim = model_args.qk_head_dim
        self.qk_nope_head_dim = model_args.qk_nope_head_dim
        self.qk_rope_head_dim = model_args.qk_rope_head_dim
        self.v_head_dim = model_args.v_head_dim
        self.kv_a_dim = self.kv_lora_rank + self.qk_rope_head_dim
        self.index_topk_freq = model_args.index_topk_freq
        self.index_skip_topk_offset = model_args.index_skip_topk_offset
        self.variance_epsilon = model_args.rms_norm_eps
        self.world_size = dist.get_world_size()


        # ── Q projection (low-rank absorbed) ──────────────────────────────
        # q_a_proj: hidden_size → q_lora_rank
        self.q_a_proj = MxFp8Linear(
            in_dim=self.hidden_size, out_dim=self.q_lora_rank,
        )
        self.q_a_layernorm = RMSNormDynamicMxFp8(hidden_size=self.q_lora_rank)
        # q_b_proj: q_lora_rank → num_heads * qk_head_dim
        self.q_b_proj = MxFp8Linear(
            in_dim=self.q_lora_rank, out_dim=self.num_heads * self.qk_head_dim,
        )

        # ── KV projection (fused latent + MQA k_rope) ─────────────────────
        # kv_a_proj_with_mqa: hidden_size → kv_lora_rank + qk_rope_head_dim
        self.kv_a_proj_with_mqa = MxFp8Linear(
            in_dim=self.hidden_size, out_dim=self.kv_a_dim,
        )
        self.kv_a_layernorm = RMSNormRopeScatter(hidden_size=self.kv_lora_rank)
        # kv_b_proj: loaded as a whole via state_dict, then split
        #    into w_kc + w_vc in post_load (apply_nz=False because the
        #    split / transpose must happen before NZ conversion).
        # kv_b_proj: kv_lora_rank → num_heads * (qk_nope_head_dim + v_head_dim)
        self.kv_b_proj = Linear(
            in_dim=self.kv_lora_rank,
            out_dim=self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
        )

        # w_kc / w_vc are *derived* tensors (not in state_dict).
        # Set as plain attributes in post_load.
        self.w_kc: torch.Tensor | None = None
        self.w_vc: torch.Tensor | None = None

        # ── Output projection ─────────────────────────────────────────────
        # o_proj: num_heads * v_head_dim → hidden_size
        self.o_proj = MxFp8Linear(
            in_dim=self.num_heads * self.v_head_dim, out_dim=self.hidden_size,
        )

        # ── DSA indexer ──
        self.indexer = DSAIndexer(
            model_args, layer_id, prefix=f"{prefix}.indexer",
        )

    def post_load(self):
        """Run after ``load_state_dict`` to:

        1. NZ-convert all submodule weights.
        2. Split ``kv_b_proj.weight`` into ``w_kc`` (Q absorption)
           and ``w_vc`` (V inverse transform) with NZ layout.
        """
        # 1. NZ-convert each submodule
        self.q_a_proj.post_load()
        self.q_b_proj.post_load()
        self.kv_a_proj_with_mqa.post_load()
        self.o_proj.post_load()
        self.indexer.post_load()

        kv_b_weight = self.kv_b_proj.weight.data
        if kv_b_weight.numel() == 0:
            return

        w_kc, w_vc = kv_b_weight.unflatten(
            0, (-1, self.qk_nope_head_dim + self.v_head_dim)
        ).split([self.qk_nope_head_dim, self.v_head_dim], dim=1)

        self.w_kc = w_kc.transpose(1, 2).contiguous().transpose(1, 2)
        self.w_vc = w_vc.contiguous().transpose(1, 2).contiguous()

    def dsa_layer_skips_topk(self, layer_id: int) -> bool:
        return (
            max(layer_id - self.index_skip_topk_offset + 1, 0)
            % self.index_topk_freq
            != 0
        )

    def prepare_attn(
        self,
        forward_batch_info: ForwardBatchInfo,
        hidden_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Q/KV 投影 + Q 吸收 + RoPE + 写 KV cache。

        Returns: ``(q_a_normed_scale, q_a_normed_out, q_out)``
            q_a_normed_scale          : fp8(e8m0) activation scale (indexer 用)
            q_a_normed_out : fp8(e4m3) Q latent (indexer 用)
            q_out          : bf16 [BS, Hl, Dkv] (稀疏注意力用)
        """
        x, q_a_normed_scale = ops.dynamic_mx_quant(hidden_state)

        q_a_proj_out = self.q_a_proj(x, q_a_normed_scale)

        q_a_normed_out, q_a_normed_scale = self.q_a_layernorm(
            q_a_proj_out, self.variance_epsilon
        )

        q_b_proj_out = self.q_b_proj(q_a_normed_out, q_a_normed_scale)

        q_out = ops.matmul_rope(
            q_b_proj_out, self.w_kc, forward_batch_info.mla_sin_cache, forward_batch_info.mla_cos_cache
        )
        q_out = ops.reshape(q_out)  # [BS, 1, H, Dkv] → [BS, H, Dkv]

        kv_a_out = self.kv_a_proj_with_mqa(x, q_a_normed_scale)

        self.kv_a_layernorm(
            kv_a_out,
            forward_batch_info.mla_sin_cache,
            forward_batch_info.mla_cos_cache,
            forward_batch_info.k_cache,
            forward_batch_info.slot_mapping,
        )

        return q_a_normed_scale, q_a_normed_out, q_out

    def forward(
        self,
        forward_batch_info: ForwardBatchInfo,
        hidden_state: torch.Tensor,
        prev_topk_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_a_normed_scale, q_a_normed_out, q_out = self.prepare_attn(forward_batch_info, hidden_state)

        is_skip_topK = self.dsa_layer_skips_topk(self.layer_id)
        topk_indices = self.indexer(
            forward_batch_info,
            hidden_state,
            q_a_normed_out,
            q_a_normed_scale,
            prev_topk_indices=prev_topk_indices,
            is_skip_topK=is_skip_topK,
        )

        attn_output = ops.kv_quant_sparse_flash_attention(
            q_out,
            forward_batch_info.k_cache,
            forward_batch_info.v_cache,
            topk_indices,
            None,
            None,
            forward_batch_info.block_tables,
            forward_batch_info.q_seq_len,
            forward_batch_info.kv_seq_len,
            1.0,
            3,
            self.qk_rope_head_dim,
        )

        attn_mm_output = ops.matmul(attn_output, self.w_vc)

        attn_mm_fp8_out, attn_mm_fp8_scale = ops.dynamic_mx_quant(
            attn_mm_output
        )
        o_output = self.o_proj(attn_mm_fp8_out, attn_mm_fp8_scale)

        if self.world_size > 1:
            o_output = ops.all_reduce_v2(o_output)

        return o_output, topk_indices

    def extra_repr(self) -> str:
        return (
            f"num_heads={self.num_heads}, "
            f"q_lora_rank={self.q_lora_rank}, "
            f"kv_lora_rank={self.kv_lora_rank}, "
            f"qk_nope_head_dim={self.qk_nope_head_dim}, "
            f"qk_rope_head_dim={self.qk_rope_head_dim}, "
            f"v_head_dim={self.v_head_dim}"
        )

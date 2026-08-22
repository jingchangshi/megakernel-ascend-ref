from __future__ import annotations

import torch
import torch.nn as nn
import torch_npu
import torch.nn.functional as F
import torch.distributed as dist

from blockrt.models.glm_5_2.model_args import ForwardBatchInfo, ModelArgsGLM5
from blockrt.models.glm_5_2.communicator import AllReduce
from blockrt.models.glm_5_2.linear import Linear

ops = torch.ops.mk_ascendc

# ACL_FORMAT_FRACTAL_NZ = 29
_NZ_FORMAT = 29
MX_BLOCK_SIZE = 32


def round_up(val: int, align: int) -> int:
    if align == 0:
        return 0
    return -(val // -align) * align


class MxFp8Linear(nn.Module):
    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            trans_b: bool = False,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim, dtype=torch.float8_e4m3fn), requires_grad=False)
        self.weight_scale = nn.Parameter(torch.empty(out_dim, in_dim // MX_BLOCK_SIZE, dtype=torch.uint8),
                                         requires_grad=False)
        self.trans_b = trans_b

    def preprocess_weights(self):
        block_size = (32, 16)
        r = round_up(self.weight.shape[0], block_size[0])
        c = round_up(self.weight.shape[1], block_size[1])
        r_pad = r - self.weight.shape[0]
        c_pad = c - self.weight.shape[1]
        nd_mat = F.pad(self.weight, ((0, r_pad, 0, c_pad)))

        if self.weight.device.type == "npu":
            # ACL_FORMAT_ND
            weight_nd = torch_npu.npu_format_cast(self.weight, 2)
        
        nd_mat = F.pad(weight_nd, ((0, r_pad, 0, c_pad)))

        nz_mat = torch.permute(
            torch.reshape(
                nd_mat,
                (r // block_size[0], block_size[0], c // block_size[1], block_size[1]),
            ),
            [0, 2, 3, 1],
        )
        self.weight = nn.Parameter(torch.ops.npu.npu_format_cast(nz_mat, _NZ_FORMAT), requires_grad=False)

    def forward(self, x: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        if not self.trans_b:
            # 需要做个reshape，不用permute
            if torch.ops.npu.get_npu_format(self.weight) != _NZ_FORMAT:
                self.preprocess_weights() 
            else: 
                block_size = (32, 16)
                r, c = self.weight.shape
 
                nz_mat = self.weight.as_strided(
                    (r // block_size[0], c // block_size[1], block_size[1], block_size[0]),
                    (block_size[0] * c, block_size[1], 1, c),
                )
 
                self.weight = nn.Parameter(torch.ops.npu.npu_format_cast(nz_mat, _NZ_FORMAT), requires_grad=False)
            return ops.matmul_mxfp8(x, self.weight, x_scale, self.weight_scale)
        else:
            return ops.matmul_mxfp8_colmajor(x, self.weight, x_scale, self.weight_scale)


class RMSNormDynamicMxFp8(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=dtype), requires_grad=False)

    def forward(
            self, x: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.weight.dtype == torch.float32:
            self.weight = nn.Parameter(self.weight.to(torch.bfloat16), requires_grad=False)
        return ops.rms_norm_dynamic_mxfp8(x, self.weight, eps)


class RMSNormRopeScatter(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=dtype), requires_grad=False)

    def forward(
            self,
            x: torch.Tensor,
            sin_cache: torch.Tensor,
            cos_cache: torch.Tensor,
            k_cache: torch.Tensor,
            slot_mapping: torch.Tensor,
            eps: float
    ):
        if self.weight.dtype == torch.float32:
            self.weight = nn.Parameter(self.weight.to(torch.bfloat16), requires_grad=False)
        return ops.rms_norm_rope_scatter(
            x, self.weight, sin_cache, cos_cache, k_cache, slot_mapping, eps
        )


class LayerNorm(nn.Module):
    def __init__(
            self,
            normalized_shape: int,
            dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.normalized_shape = torch.Tensor([normalized_shape]).to(torch.int64)
        self.weight = nn.Parameter(torch.empty(normalized_shape, dtype=dtype), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(normalized_shape, dtype=dtype), requires_grad=False)

    def forward(
            self, x: torch.Tensor, epsilon: float
    ) -> torch.Tensor:
        y, _, _ = ops.layer_norm_v4(
            x, self.normalized_shape, self.weight, self.bias, epsilon
        )
        return y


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
        self.epsilon = model_args.rms_norm_eps

        # wq_b: q_lora_rank → index_n_heads * index_head_dim
        self.wq_b = MxFp8Linear(
            in_dim=self.q_lora_rank,
            out_dim=self.index_n_heads * self.index_head_dim,
            trans_b=True
        )
        # wk: hidden_size → index_head_dim
        self.wk = Linear(self.hidden_size, self.index_head_dim, quantized=False)
        # weights_proj: hidden_size → index_n_heads
        self.weights_proj = Linear(self.hidden_size, self.index_n_heads, quantized=False)

        # k_norm: layernorm over index_head_dim
        self.k_norm = LayerNorm(normalized_shape=self.index_head_dim, dtype=torch.float32)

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

        index_cos_sin_cache = torch.zeros(128, 128, dtype=torch.bfloat16).npu()
        # todo
        idx_q = idx_q.reshape(-1, self.index_head_dim)
        idx_q = ops.matmul(idx_q, index_cos_sin_cache)

        # num_tokens = idx_q.shape[0]

        # idx_q = idx_q.reshape(
        #     num_tokens,
        #     self.index_n_heads,
        #     self.index_head_dim,
        # )

        # # ------------------------------------------------
        # # index_cos_sin_cache:
        # # [B, 128]
        # #
        # # 前 64: expanded cos
        # # 后 64: expanded sin
        # # ------------------------------------------------
        # index_cos, index_sin = torch.split(
        #     index_cos_sin_cache,
        #     64,   # 64
        #     dim=-1,
        # )

        # # [B,64] -> [B,1,64]
        # # head 维广播
        # index_cos = index_cos.unsqueeze(1)
        # index_sin = index_sin.unsqueeze(1)

        # # ------------------------------------------------
        # # index Q:
        # # [B,32,128]
        # #
        # # RoPE 部分 64
        # # NoPE 部分 64
        # # ------------------------------------------------

        # q_pe = idx_q[..., :64]       # [B,32,64]
        # q_nope = idx_q[..., 64:]     # [B,32,64]

        # # ------------------------------------------------
        # # GLM-5.2 indexer 使用 interleaved RoPE
        # #
        # # pair:
        # #   (q0, q1)
        # #   (q2, q3)
        # #   ...
        # # ------------------------------------------------

        # q_even = q_pe[..., 0::2]    # [B,32,32]
        # q_odd  = q_pe[..., 1::2]    # [B,32,32]

        # # 你的 cos/sin 已经 repeat_interleave：
        # #
        # # cos = [c0,c0,c1,c1,...]
        # # sin = [s0,s0,s1,s1,...]
        # #
        # # 所以只取偶数位置即可恢复 32 个 pair coefficient

        # cos = index_cos[..., 0::2]  # [B,1,32]
        # sin = index_sin[..., 0::2]  # [B,1,32]

        # q_even_rot = q_even * cos - q_odd * sin
        # q_odd_rot  = q_odd  * cos + q_even * sin

        # # [B,32,32,2] -> [B,32,64]
        # q_pe = torch.stack(
        #     (q_even_rot, q_odd_rot),
        #     dim=-1,
        # ).flatten(-2)

        # # [B,32,64] + [B,32,64]
        # # -> [B,32,128]
        # idx_q = torch.cat(
        #     [q_pe, q_nope],
        #     dim=-1,
        # )

        # ----------------------------------------
        # dynamic_quant_v2 的 BlockRT ABI 是 2D
        # ----------------------------------------
        idx_q = idx_q.reshape(
            -1,
            self.index_head_dim,
        )


        idx_q, idx_q_scale, _ = ops.dynamic_quant_v2(idx_q)

        idx_k = self.wk(hidden_state)

        idx_k = self.k_norm(idx_k, self.epsilon)

        idx_k = ops.matmul(idx_k, index_cos_sin_cache)

        # # ============================================================
        # # 1. 解析 SGLang 传进来的 index RoPE cache
        # #
        # # index_cos_sin_cache:
        # # [B, 128]
        # #   ├── cos: [B, 64]
        # #   └── sin: [B, 64]
        # #
        # # 注意这里的 cos/sin 已经 repeat_interleave 过：
        # # cos = [c0,c0,c1,c1,...]
        # # sin = [s0,s0,s1,s1,...]
        # # ============================================================

        # index_cos, index_sin = torch.split(
        #     index_cos_sin_cache,
        #     64,       # 64
        #     dim=-1,
        # )

        # # [B, 64]
        # assert index_cos.shape[-1] == 64
        # assert index_sin.shape[-1] == 64


        # # ============================================================
        # # 2. index K 拆成 RoPE / NoPE
        # # ============================================================

        # k_pe = idx_k[..., :64]
        # k_nope = idx_k[..., 64:]

        # # k_pe   : [B, 64]
        # # k_nope : [B, 64]


        # # ============================================================
        # # 3. GLM-5.2 indexer 是 interleaved RoPE
        # #
        # # pair:
        # #   (k0, k1)
        # #   (k2, k3)
        # #   ...
        # # ============================================================

        # k_even = k_pe[..., 0::2]
        # k_odd = k_pe[..., 1::2]

        # # [B, 32]
        # assert k_even.shape[-1] == 32
        # assert k_odd.shape[-1] == 32


        # # cache 已经 repeat_interleave，所以：
        # #
        # # [c0,c0,c1,c1,...]
        # #  ↓ 0::2
        # # [c0,c1,c2,...]
        # #
        # cos = index_cos[..., 0::2]
        # sin = index_sin[..., 0::2]

        # # cos/sin: [B, 32]


        # # ============================================================
        # # 4. 真正的 RoPE
        # # ============================================================

        # k_even_rot = k_even * cos - k_odd * sin
        # k_odd_rot = k_odd * cos + k_even * sin

        # # 都是 [B,32]


        # # interleave 回：
        # #
        # # [even0, odd0, even1, odd1, ...]
        # #
        # k_pe = torch.stack(
        #     (k_even_rot, k_odd_rot),
        #     dim=-1,
        # ).flatten(-2)

        # # [B, 64]


        # # ============================================================
        # # 5. 拼回完整 index K
        # # ============================================================

        # idx_k = torch.cat(
        #     (k_pe, k_nope),
        #     dim=-1,
        # )

        idx_k, idx_k_scale, _ = ops.dynamic_quant_v2(idx_k)

        index_k_buffer = ops.scatter_update(index_k_buffer[self.layer_id], slot_mapping, idx_k)
        index_k_scale_buffer = ops.scatter_update(index_k_scale_buffer[self.layer_id], slot_mapping, idx_k_scale.reshape(-1, 1))

        weights = self.weights_proj(hidden_state)

        # todo
        idx_q = idx_q.reshape(forward_batch_info.q_seq_len.shape[0], -1, self.index_n_heads, self.index_head_dim)
        idx_q_scale = idx_q_scale.reshape(forward_batch_info.q_seq_len.shape[0], -1, self.index_n_heads)
        weights = weights.reshape(forward_batch_info.q_seq_len.shape[0], -1, self.index_n_heads)
        topk_indices = ops.quant_lightning_indexer(
            idx_q,
            index_k_buffer.reshape(-1, 128, 1, 128),
            weights,
            idx_q_scale,
            index_k_scale_buffer.reshape(-1, 128, 1),
            forward_batch_info.q_seq_len,
            forward_batch_info.kv_seq_len,
            forward_batch_info.block_tables,
            self.index_topk,
            3,
        )
        return topk_indices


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
        self.num_heads = model_args.num_attention_heads // dist.get_world_size()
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
        self.q_a_layernorm = RMSNormDynamicMxFp8(hidden_size=self.q_lora_rank, dtype=torch.float32)
        # q_b_proj: q_lora_rank → num_heads * qk_head_dim
        self.q_b_proj = MxFp8Linear(
            in_dim=self.q_lora_rank, out_dim=self.num_heads * self.qk_head_dim,
        )

        # ── KV projection (fused latent + MQA k_rope) ─────────────────────
        # kv_a_proj_with_mqa: hidden_size → kv_lora_rank + qk_rope_head_dim
        self.kv_a_proj_with_mqa = MxFp8Linear(
            in_dim=self.hidden_size, out_dim=self.kv_a_dim,
        )
        self.kv_a_layernorm = RMSNormRopeScatter(hidden_size=self.kv_lora_rank, dtype=torch.float32)
        # kv_b_proj: loaded as a whole via state_dict, then split
        #    into w_kc + w_vc in post_load (apply_nz=False because the
        #    split / transpose must happen before NZ conversion).
        # kv_b_proj: kv_lora_rank → num_heads * (qk_nope_head_dim + v_head_dim)
        self.kv_b_proj = Linear(self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
                                quantized=False)

        # w_kc / w_vc are *derived* tensors (not in state_dict).
        # Set as plain attributes in post_load.
        self.w_kc: torch.Tensor | None = None
        self.w_vc: torch.Tensor | None = None

        # ── Output projection ─────────────────────────────────────────────
        # o_proj: num_heads * v_head_dim → hidden_size
        self.o_proj = MxFp8Linear(
            in_dim=self.num_heads * self.v_head_dim,
            out_dim=self.hidden_size,
            trans_b=True,
        )

        # ── DSA indexer ──
        self.indexer = DSAIndexer(
            model_args, layer_id, prefix=f"{prefix}.indexer",
        )

        if self.world_size > 1:
            self.all_reduce = AllReduce()

    def preprocess_weights(self):
        """Run after ``load_state_dict`` to:

        Split ``kv_b_proj.weight`` into ``w_kc`` (Q absorption)
        and ``w_vc`` (V inverse transform) with NZ layout.
        """

        kv_b_weight = self.kv_b_proj.weight.data
        if kv_b_weight.numel() == 0:
            return

        w_kc, w_vc = kv_b_weight.unflatten(
            0, (-1, self.qk_nope_head_dim + self.v_head_dim)
        ).split([self.qk_nope_head_dim, self.v_head_dim], dim=1)

        self.w_kc = w_kc.contiguous()
        self.w_vc = w_vc.transpose(1, 2).contiguous()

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Q/KV 投影 + Q 吸收 + RoPE + 写 KV cache。

        Returns: ``(q_a_normed_scale, q_a_normed_out, q_out)``
            q_a_normed_scale          : fp8(e8m0) activation scale (indexer 用)
            q_a_normed_out : fp8(e4m3) Q latent (indexer 用)
            q_out          : bf16 [BS, Hl, Dkv] (稀疏注意力用)
        """
        if self.w_kc == None or self.w_vc == None:
            self.preprocess_weights()
        x, x_scale = ops.dynamic_mx_quant(hidden_state)

        # todo
        x_scale = x_scale.reshape(x_scale.shape[0], -1)

        q_a_proj_out = self.q_a_proj(x, x_scale)

        q_a_normed_out, q_a_normed_scale = self.q_a_layernorm(
            q_a_proj_out, self.variance_epsilon
        )

        q_b_proj_out = self.q_b_proj(q_a_normed_out, q_a_normed_scale)

        q_out = ops.matmul_rope(
            q_b_proj_out, self.w_kc, forward_batch_info.mla_sin_cache, forward_batch_info.mla_cos_cache
        )
        # todo
        q_out = q_out.reshape(forward_batch_info.q_seq_len.shape[0],
                              q_out.shape[0] // forward_batch_info.q_seq_len.shape[0], q_out.shape[1], q_out.shape[2])

        kv_a_out = self.kv_a_proj_with_mqa(x, x_scale)

        kvkr_cache = self.kv_a_layernorm(
            kv_a_out,
            forward_batch_info.mla_sin_cache,
            forward_batch_info.mla_cos_cache,
            forward_batch_info.k_cache[self.layer_id],
            forward_batch_info.slot_mapping,
            self.variance_epsilon
        )

        return q_out, kvkr_cache, q_a_normed_out, q_a_normed_scale

    def forward(
            self,
            forward_batch_info: ForwardBatchInfo,
            hidden_state: torch.Tensor,
            prev_topk_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_out, kvkr_cache, q_a_normed_out, q_a_normed_scale = self.prepare_attn(forward_batch_info, hidden_state)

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
            kvkr_cache,
            kvkr_cache,
            topk_indices,
            forward_batch_info.block_tables,
            forward_batch_info.q_seq_len,
            forward_batch_info.kv_seq_len,
            1.0,
            3,
            self.qk_rope_head_dim,
        )

        # todo, (B, S, N, D) -> (B * S, N, D)
        attn_output = attn_output.reshape(-1, *attn_output.shape[2:])

        attn_mm_output = ops.matmul_transpose(attn_output, self.w_vc)

        # todo
        attn_mm_output = attn_mm_output.reshape(attn_mm_output.shape[0], -1)

        attn_mm_fp8_out, attn_mm_fp8_scale = ops.dynamic_mx_quant(
            attn_mm_output
        )
        # todo
        attn_mm_fp8_scale = attn_mm_fp8_scale.reshape(attn_mm_fp8_scale.shape[0], -1)

        o_output = self.o_proj(attn_mm_fp8_out, attn_mm_fp8_scale)

        if self.world_size > 1:
            o_output = self.all_reduce(o_output)

        return o_output, topk_indices


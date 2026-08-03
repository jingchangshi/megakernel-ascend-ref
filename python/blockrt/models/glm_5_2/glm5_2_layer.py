"""GLM5.2 decoder layer — attention (MLA), dense MLP, MoE.

Each module accepts a ``prefix`` parameter (matching the HF checkpoint key path
without ``model.``) and implements ``load_weights(hf_dict)`` for self-contained
weight loading.

Reference: vLLM ``DeepseekV2Attention`` / ``DeepseekV2MoE``
https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/deepseek_v2.py
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from blockrt.models.glm_5_2.model_args import ModelArgsGLM5, ForwardBatchInfo
from blockrt.models.glm_5_2.modules.glm5_2_attention import Glm52Attention
from blockrt.models.glm_5_2.layernorm import RMSNorm
from blockrt.models.glm_5_2.linear import Linear, GateLinear
from blockrt.models.glm_5_2.quant_linear import W4A8Linear, W4A8GroupedLinear
from blockrt.models.glm_5_2.moe import *
from blockrt.models.glm_5_2.communicator import AllReduce
from blockrt.models.glm_5_2.activation import SwigluGroupQuant
from blockrt.models.glm_5_2.elementwise import Add, Cumsum

# ============================================================================

# ============================================================================
#  Dense MLP  (SwiGLU)

class Glm52DenseMLP(nn.Module):
    """Standard SwiGLU dense feed-forward, with optional W4A8 quantization.

    ``out = down(silu(gate(x)) * up(x))``

    When ``quantized=True``, stores separate ``gate_proj`` / ``up_proj``
    weights and the forward uses ``dynamic_mx_quant`` + ``batchmatmul`` +
    ``swiglu_group_quant`` for W4A8 computation.

    Args:
        hidden_size: Input/output dimension.
        intermediate_size: Intermediate (ffn) dimension.
        prefix: Full HF key path (e.g. ``model.layers.0.mlp.shared_experts``).
        quantized: If True, use W4A8 quantized path (Ascend 950).
    """

    def __init__(
            self,
            hidden_size: int,
            intermediate_size: int,
            prefix: str = "",
            quantized: bool = False,
    ):
        super().__init__()
        self.prefix = prefix
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.quantized = quantized

        ffn_size = intermediate_size // 2
        if not quantized:
            self.up_proj = Linear(hidden_size, intermediate_size, quantized=False)
            self.down_proj = Linear(ffn_size, hidden_size, quantized=False)
        else:
            # 4D NZ format: [N/16, K/32, 16, 32] for FP4 packed weights
            # Scales: [N, ceil(K/64), MX_SCALE_COPY_GROUP_NUM(=2)]
            ff2_k = hidden_size // 2  # K after dynamic_mx_quant halves hidden_size
            self.gate_proj = Linear(
                hidden_size, ffn_size, quantized=True,
                weight_shape=(intermediate_size // 16, ff2_k // 32, 16, 32),
                weight_dtype=torch.uint8,
                scale_shape=(intermediate_size, (ff2_k + 63) // 64, 2),
            )
            self.up_proj = Linear(
                hidden_size, ffn_size, quantized=True,
                weight_shape=(intermediate_size // 16, ff2_k // 32, 16, 32),
                weight_dtype=torch.uint8,
                scale_shape=(intermediate_size, (ff2_k + 63) // 64, 2),
            )
            dp_k = ffn_size  # K for down_proj after dynamic_mx_quant
            self.down_proj = Linear(
                ffn_size, hidden_size, quantized=True,
                weight_shape=(hidden_size // 16, dp_k // 32, 16, 32),
                weight_dtype=torch.uint8,
                scale_shape=(hidden_size, (dp_k + 63) // 64, 2),
            )
    # ── Forward ───────────────────────────────────────────────────────────

    def forward(self, x: Tensor) -> Tensor:
        if self.quantized:
            return self._forward_quant(x)
        gate_up = self.up_proj(x)
        x = torch.ops.mk_ascendc.swiglu(gate_up, dim=-1)
        return self.down_proj(x)

    def _forward_quant(self, x: Tensor) -> Tensor:
        """W4A8 quantized forward: fused gate+up + swiglu_group_quant.

        The checkpoint stores a fused gate+up weight (``[intermediate_size,
        hidden_size//2]``).  A single ``batchmatmul`` via ``gate_proj``
        produces the fused output ``[M, intermediate_size]``, which
        ``swiglu_group_quant`` splits internally into gate / up.

        Matches real profiler trace (QuantBatchMatmulV3 × 2 per DenseMLP):
            fused   = quant_matmul_v3(x_fp8, w_fused_fp4, w_scale, x_scale)
            h       = swiglu_group_quant(fused)
            down    = quant_matmul_v3(h_fp8, down_w, down_scale, h_scale)
        """
        # # 1. Quantize activation: BF16 → FP8 + E8M0 scale
        x_fp8, x_scale = torch.ops.mk_ascendc.dynamic_mx_quant(x)

        # dynamic_mx_quant会减半hiddensize
        up = self.up_proj(x_fp8, x_scale)  # [M, intermediate_size]

        # 2. Gate/Up via grouped_matmul_w4a8 (num_experts=1)
        x = torch.ops.mk_ascendc.swiglu(up)

        h_fp8, h_scale = torch.ops.mk_ascendc.dynamic_mx_quant(x)
        # 3. SwiGLU on BF16
        return self.down_proj(h_fp8, h_scale)


class Glm52MoESharedExpert(nn.Module):
    def __init__(
        self,
        model_args: ModelArgsGLM5,
        prefix: str = "",
        quantized: bool = False,
    ):
        super().__init__()
        n_shared_experts = model_args.n_shared_experts
        assert(n_shared_experts == 1)
        self.prefix = prefix
        up_in_features = model_args.hidden_size
        up_out_features = model_args.moe_intermediate_size
        down_in_features = model_args.moe_intermediate_size
        down_out_features = model_args.hidden_size
        # `in_features` passed to MXFP8Linear is K_bytes (FP4 packed:
        # 1 byte = 2 FP4 elements).  dynamic_mx_quant halves hidden_size,
        # so K_bytes = hidden_size // 2.  block_size=16 ⇒ n_blocks = K_bytes/16
        # which matches the checkpoint scale layout.
        self.up_proj = W4A8Linear(up_in_features, int(up_out_features / 2), 32, 16, True)
        self.activ = SwigluGroupQuant(-1, n_shared_experts)
        # down_proj: block_size=16 keeps n_blocks = 1024/16 = 64, matching the
        # checkpoint (the previous block_size=96 only produced 64 via the old
        # buggy out_features-based n_blocks formula: 6144/96 = 64).
        #torch.empty(int(in_features//blk_in), out_features//blk_out, blk_in, blk_out, dtype=torch.uint8),
        self.down_proj = W4A8Linear(int(down_in_features / 2), down_out_features , 32, 16)

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states, x_scale = torch.ops.mk_ascendc.dynamic_mx_quant(hidden_states)
        hidden_states = self.up_proj(hidden_states)
        expandedXOut, expandedXOutScale_, expandedXOutOri_ = self.activ(hidden_states)
        expandedXOut = self.down_proj(expandedXOut)
        return expandedXOut

class Glm52MoEExpert(nn.Module):
    def __init__(
        self,
        model_args: ModelArgsGLM5,
        prefix: str = "",
        quantized: bool = False,
    ):
        super().__init__()
        self.prefix = prefix

        num_experts = model_args.n_routed_experts
        up_in_features = model_args.hidden_size
        up_out_features = model_args.moe_intermediate_size
        down_in_features = model_args.moe_intermediate_size
        down_out_features = model_args.hidden_size

        self.init_routing = MoeInitRouting()
        self.up_proj = W4A8GroupedLinear(num_experts, up_in_features, up_out_features, 32, 16, True)
        self.activ = SwigluGroupQuant(-1, model_args.num_experts_per_tok)
        self.down_proj = W4A8GroupedLinear(num_experts, down_in_features, down_out_features, 32, 16, False)
        self.finalize_routing = MoeFinalizeRouting()
        self.compute_expert_tokens = Cumsum()

    def forward(self, hidden_states: Tensor, topk_out: Tensor, expert_idx_out: Tensor) -> Tensor:
        expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut = self.init_routing(hidden_states, expert_idx_out)
        # expertTokensCountOrCumsumOut后面cumsum结果作为grouplist
        expertTokensCountOrCumsumOut = self.compute_expert_tokens(expertTokensCountOrCumsumOut)
        expandedXOut = self.up_proj(expandedXOut, expertTokensCountOrCumsumOut)
        expandedXOut, expandedXOutScale_, expandedXOutOri_ = self.activ(expandedXOut)
        expandedXOut = self.down_proj(expandedXOut, expertTokensCountOrCumsumOut)
        x_out = self.finalize_routing(expandedXOut, expandedRowIdxOut, expert_idx_out, topk_out)
        return x_out

# ============================================================================
#  MoE  (Mixture of Experts)
# ============================================================================

class Glm52MoE(nn.Module):
    """GLM5.2 Mixture-of-Experts, with optional W4A8 quantization.

    * Router: ``x → gate → top-k softmax``
    * Per-expert gate/up/down via ``grouped_matmul``
    * Shared experts (dense MLP, added after routed output)

    When ``quantized=True``, routed expert weights are stored as FP4 (E2M1)
    with E8M0 per-block scales for W4A8 grouped matmul.

    Args:
        model_args: Model configuration.
        prefix: Full HF key path (e.g. ``model.layers.3.mlp``).
        quantized: If True, use W4A8 quantized path (Ascend 950).
    """

    def __init__(
            self,
            model_args: ModelArgsGLM5,
            prefix: str = "",
            quantized: bool = False,
    ):
        super().__init__()
        self.prefix = prefix
        self.experts = Glm52MoEExpert(model_args)
        self.shared_experts = Glm52MoESharedExpert(model_args)
        self.all_reduce = AllReduce()
        num_experts = model_args.n_routed_experts
        #self.gate = GateLinear(model_args.hidden_size, num_experts)
        self.gate = MoeGating("", model_args.num_experts_per_tok, torch.bfloat16, model_args.hidden_size, num_experts, with_bias = True)

    def forward(self, hidden_states: Tensor) -> Tensor:
        topk_out, expert_idx_out, norm_out = self.gate(hidden_states)
        x_out = self.experts(hidden_states, topk_out, expert_idx_out)
        x_shared = self.shared_experts(hidden_states)
        x_out = torch.ops.mk_ascendc.add(x_out, x_shared)
        x_out = self.all_reduce(x_out)
        return x_out


# ============================================================================
#  Decoder Layer
# ============================================================================

class Glm52DecoderLayer(nn.Module):
    def __init__(
            self,
            model_args: ModelArgsGLM5,
            is_moe_layer: bool,
            layer_id: int,
            prefix: str = "",
    ):
        super().__init__()
        self.prefix = prefix
        self.layer_idx = layer_id
        # Layer norms
        self.input_layernorm = RMSNorm(
            model_args.hidden_size, model_args.rms_norm_eps, dtype=torch.bfloat16,
        )
        self.post_attention_layernorm = RMSNorm(
            model_args.hidden_size, model_args.rms_norm_eps, dtype=torch.bfloat16,
        )
        self.self_attn = Glm52Attention(
            model_args, layer_id, prefix=f"{prefix}.self_attn",
        )
        # Self-attention
        if is_moe_layer:
            self.mlp = Glm52MoE(
                model_args, prefix=f"{prefix}.mlp",
                quantized=model_args.quantized,
            )
        else:
            self.mlp = Glm52DenseMLP(
                hidden_size=model_args.hidden_size,
                intermediate_size=model_args.intermediate_size,
                prefix=f"{prefix}.mlp",
                quantized=model_args.quantized,
            )

    def forward(self, forward_batch_info:ForwardBatchInfo, positions, hidden_state, residual, prev_topk_indices=None):
        # ① input_layernorm: 对输入做 RMSNorm + residual 融合
        #    第一层 residual=None 用单独 RMSNorm; 后续层用融合 AddRmsNorm
        hidden_state, residual = self.input_layernorm(hidden_state, residual)

        # hidden_states = self.self_attn(forward_batch_info, positions, hidden_states, self.layer_idx)
        # hidden_state, topk_indices = self.self_attn(
        #     forward_batch_info,
        #     hidden_state,
        #     prev_topk_indices=prev_topk_indices,
        # )

        # ③ post_attention_layernorm: 对注意力输出做 RMSNorm + residual 融合
        hidden_state, residual = self.post_attention_layernorm(hidden_state, residual)

        # ④ mlp: 前馈网络 (Dense MLP 或 MoE)
        hidden_state = self.mlp(hidden_state)

        return hidden_state, residual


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
from blockrt.models.glm_5_2.elementwise import Add, Cumsum, Abs, CompactActiveExperts
from blockrt.ops.registry import _set_layer_id, _reset_layer_id

# ============================================================================

# ============================================================================
#  Dense MLP  (SwiGLU)

class Glm52DenseMLP(nn.Module):
    """Standard SwiGLU dense feed-forward, with optional W4A8 quantization.

    ``out = down(silu(gate(x)) * up(x))``

    When ``quantized=True``, stores separate ``gate_proj`` / ``up_proj``
    weights and the forward uses ``dynamic_mx_quant`` + ``batchmatmul`` +
    ``swiglu_group_quant`` for W4A8 computation.

    Supports tensor parallelism (TP):
    - gate/up: column parallel → split N dimension (no communication)
    - down:   row parallel    → split K dimension → allreduce

    Args:
        hidden_size: Input/output dimension.
        intermediate_size: Intermediate (ffn) dimension.
        prefix: Full HF key path (e.g. ``model.layers.0.mlp.shared_experts``).
        quantized: If True, use W4A8 quantized path (Ascend 950).
        tp_size: Tensor parallelism degree. 1 = no TP.
    """

    def __init__(
            self,
            hidden_size: int,
            intermediate_size: int,
            prefix: str = "",
            quantized: bool = False,
            tp_size: int = 1,
            tp_rank: int = 0,
    ):
        super().__init__()
        self.prefix = prefix
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.quantized = quantized
        self.tp_size = tp_size
        self.tp_rank = tp_rank

        ffn_size = intermediate_size // 2
        if not quantized:
            # Column parallel: split output (N) dimension
            self.gate_up_proj = Linear(hidden_size, intermediate_size // tp_size, quantized=False)
            # Row parallel: split input (K) dimension
            self.down_proj = Linear(ffn_size, hidden_size, quantized=False)
        else:
            # Logical W4 NZ: [K/32, N/16, 16, 32]. Linear allocates the
            # physical FP4x2 uint8 storage as [K/64, N/16, 16, 32], while
            # batchmatmul restores the logical shape for host tiling.
            # Scales: [N, K/64, MX_SCALE_COPY_GROUP_NUM(=2)].
            gate_n = intermediate_size // tp_size  # Column parallel: split N
            # self.gate_proj = Linear(
            #     hidden_size, ffn_size, quantized=True,
            #     weight_shape=(gate_n // 16, (hidden_size // 2) // 32, 16, 32),
            #     weight_dtype=torch.uint8,
            #     scale_shape=(gate_n, (hidden_size + 63) // 64, 2),
            # )
            self.gate_up_proj = Linear(
                hidden_size, gate_n, quantized=True,
                weight_shape=(hidden_size // 32, gate_n * 2 // 16,  16, 32),
                weight_dtype=torch.uint8,
                scale_shape=(gate_n * 2, hidden_size // 32 // 2, 2),
            )
            down_k = gate_n
            # 输出大小因为allreduce，不要除以tp_size
            self.down_proj = Linear(
                ffn_size, hidden_size, quantized=True,
                weight_shape=(down_k // 32, hidden_size // 16, 16, 32),
                weight_dtype=torch.uint8,
                scale_shape=(hidden_size, down_k // 32 // 2, 2),
            )

        if tp_size > 1:
            self.all_reduce = AllReduce()
        self._alignment_tensors: dict[str, Tensor] = {}

    # ── Forward ───────────────────────────────────────────────────────────

    @staticmethod
    def _use_override(name: str, computed: Tensor, override: Tensor | None) -> Tensor:
        if override is None:
            return computed
        if (
            override.shape != computed.shape
            or override.dtype != computed.dtype
            or override.device != computed.device
        ):
            raise ValueError(
                f"{name} override metadata mismatch: computed="
                f"(shape={tuple(computed.shape)}, dtype={computed.dtype}, "
                f"device={computed.device}), override="
                f"(shape={tuple(override.shape)}, dtype={override.dtype}, "
                f"device={override.device})"
            )
        return override

    def forward(
        self,
        x: Tensor,
        gate_up_override: Tensor | None = None,
        swiglu_override: Tensor | None = None,
    ) -> Tensor:
        mlp_input = x
        if self.quantized:
            return self._forward_quant(x, gate_up_override, swiglu_override)
        computed_gate_up = self.gate_up_proj(x)
        gate_up_input = self._use_override(
            "gate_up_output", computed_gate_up, gate_up_override
        )
        computed_swiglu = torch.ops.mk_ascendc.swiglu(gate_up_input, dim=-1)
        down_input = self._use_override(
            "swiglu_output", computed_swiglu, swiglu_override
        )
        out = self.down_proj(down_input)
        print(f"[Glm52DenseMLP]{out.shape=}", flush=True)
        if self.tp_size > 1:
            out = self.all_reduce(out)
        self._alignment_tensors = {
            "input_denseMlpOp": mlp_input,
            "input_gateUpProjOp": mlp_input,
            "output_gateUpProjOp": computed_gate_up,
            "input_siluAndMulOp": gate_up_input,
            "output_siluAndMulOp": computed_swiglu,
            "input_downProjOp": down_input,
            "output_downProjOp": out,
            "dense_gate_up_output": computed_gate_up,
            "dense_swiglu_output": computed_swiglu,
            "dense_down_output": out,
        }
        return out

    def _forward_quant(
        self,
        x: Tensor,
        gate_up_override: Tensor | None = None,
        swiglu_override: Tensor | None = None,
    ) -> Tensor:
        """W4A8 quantized forward with optional TP allreduce."""
        mlp_input = x
        x_fp8, x_scale = torch.ops.mk_ascendc.dynamic_mx_quant(x)

        # Column parallel: each device produces [M, intermediate_size/tp]
        computed_up = self.gate_up_proj(x_fp8, x_scale)
        swiglu_input = self._use_override(
            "gate_up_output", computed_up, gate_up_override
        )

        # SwiGLU halves: [M, ffn_size/tp]
        computed_swiglu = torch.ops.mk_ascendc.swiglu(swiglu_input)
        down_input = self._use_override(
            "swiglu_output", computed_swiglu, swiglu_override
        )

        h_fp8, h_scale = torch.ops.mk_ascendc.dynamic_mx_quant(down_input)
        # Row parallel: partial [M, hidden_size], then allreduce
        out = self.down_proj(h_fp8, h_scale)
        print(f"[Glm52DenseMLP]{out.shape=}", flush=True)
        if self.tp_size > 1:
            out = self.all_reduce(out)
        self._alignment_tensors = {
            "input_denseMlpOp": mlp_input,
            "input_gateUpProjOp": mlp_input,
            "output_gateUpProjOp": computed_up,
            "input_siluAndMulOp": swiglu_input,
            "output_siluAndMulOp": computed_swiglu,
            "input_downProjOp": down_input,
            "output_downProjOp": out,
            "dense_gate_up_output": computed_up,
            "dense_swiglu_output": computed_swiglu,
            "dense_down_output": out,
        }
        return out


class Glm52MoESharedExpert(nn.Module):
    def __init__(
        self,
        model_args: ModelArgsGLM5,
        tp_size: int = 1,
        prefix: str = "",
        quantized: bool = False,
    ):
        super().__init__()
        n_shared_experts = model_args.n_shared_experts
        assert(n_shared_experts == 1)
        self.prefix = prefix
        up_in_features = model_args.hidden_size
        up_out_features = int(model_args.moe_intermediate_size / tp_size)
        down_in_features = int(model_args.moe_intermediate_size / tp_size)
        down_out_features = model_args.hidden_size
        # `in_features` passed to MXFP8Linear is K_bytes (FP4 packed:
        # 1 byte = 2 FP4 elements).  dynamic_mx_quant halves hidden_size,
        # so K_bytes = hidden_size // 2.  block_size=16 ⇒ n_blocks = K_bytes/16
        # which matches the checkpoint scale layout.
        self.gate_up_proj = W4A8Linear(up_in_features, int(up_out_features), 32, 16, True)
        self.activ = SwigluGroupQuant(-1, n_shared_experts)
        # down_proj: block_size=16 keeps n_blocks = 1024/16 = 64, matching the
        # checkpoint (the previous block_size=96 only produced 64 via the old
        # buggy out_features-based n_blocks formula: 6144/96 = 64).
        #torch.empty(int(in_features//blk_in), out_features//blk_out, blk_in, blk_out, dtype=torch.uint8),
        self.down_proj = W4A8Linear(int(down_in_features / 2), down_out_features , 32, 16)

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states, x_scale = torch.ops.mk_ascendc.dynamic_mx_quant(hidden_states)
        hidden_states = self.gate_up_proj(hidden_states, x_scale)
        # Shared expert: no MoE routing, use a single-group group_list covering all rows
        # and a dummy expert_depend of size 1.
        M = hidden_states.shape[0]
        group_list = torch.tensor([M], dtype=torch.int64, device=hidden_states.device)
        expert_depend = torch.tensor([1], dtype=torch.int64, device=hidden_states.device)
        expanded_x, expanded_x_scale, _, _ = self.activ(hidden_states, group_list, expert_depend)
        expanded_x = self.down_proj(expanded_x, expanded_x_scale)
        return expanded_x

class Glm52MoEExpert(nn.Module):
    def __init__(
        self,
        model_args: ModelArgsGLM5,
        tp_size: int = 1,
        prefix: str = "",
        quantized: bool = False,
    ):
        super().__init__()
        self.prefix = prefix

        num_experts = model_args.n_routed_experts
        up_in_features = model_args.hidden_size
        up_out_features = int(model_args.moe_intermediate_size / tp_size)
        down_in_features = int(model_args.moe_intermediate_size / tp_size)
        down_out_features = model_args.hidden_size

        self.init_routing = MoeInitRouting()
        actual_out = up_out_features * 2
        block_in = 32
        block_out = 16
        self.w13_weight = nn.Parameter(
            torch.empty([num_experts, (up_in_features // block_in), 
                up_out_features // block_out, block_out, block_in], dtype=torch.uint8),
            requires_grad=False,
        )
        self.w13_weight_scale = nn.Parameter(
            torch.empty([num_experts, actual_out , up_in_features // block_in // 2, 2], dtype=torch.uint8),
            requires_grad=False,
        )
        self.up_proj = W4A8GroupedLinear(num_experts, up_in_features, up_out_features, 32, 16, True)
        self.activ = SwigluGroupQuant(-1, model_args.num_experts_per_tok)
        actual_out = down_out_features
        self.w2_weight = nn.Parameter(
            torch.empty([num_experts, (down_in_features // block_in // 2), 
                down_out_features // block_out, block_out, block_in], dtype=torch.uint8),
            requires_grad=False,
        )
        self.w2_weight_scale = nn.Parameter(
            torch.empty([num_experts, actual_out , down_in_features // block_in // 2, 2], dtype=torch.uint8),
            requires_grad=False,
        )
        self.down_proj = W4A8GroupedLinear(num_experts, down_in_features, down_out_features, 32, 16, False)
        self.finalize_routing = MoeFinalizeRouting()
        self.compute_expert_tokens = Cumsum()
        self.compact_active_experts = CompactActiveExperts()

    def forward(self, hidden_states: Tensor, topk_out: Tensor, expert_idx_out: Tensor) -> Tensor:
        expandedXOut, expandedRowIdxOut, expertTokensCountOrCumsumOut, expanded_scale = self.init_routing(hidden_states, expert_idx_out)
        expandedRowIdxOut = Abs()(expandedRowIdxOut)
        # expertTokensCountOrCumsumOut后面cumsum结果作为grouplist
        # raw count vector, so the graph can execute them in parallel.
        activeExperts = self.compact_active_experts(expertTokensCountOrCumsumOut)
        expertTokensCountOrCumsumOut = self.compute_expert_tokens(expertTokensCountOrCumsumOut)
        expandedXOut, ready_expert = self.up_proj(expandedXOut, expertTokensCountOrCumsumOut, expanded_scale, expertTokensCountOrCumsumOut, self.w13_weight, self.w13_weight_scale)
        # Pass group_list (expertTokensCountOrCumsumOut) and expert_depend (ready_expert) for expert-based tiling
        expandedXOut, expandedXOutScale, expandedXOutOri_, ready_expert_swiglu = self.activ(expandedXOut, expertTokensCountOrCumsumOut, ready_expert)
        expandedXOut, ready_expert_ = self.down_proj(expandedXOut, expertTokensCountOrCumsumOut, expandedXOutScale, ready_expert_swiglu, self.w2_weight, self.w2_weight_scale)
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
            tp_size: int = 1,
            prefix: str = "",
            quantized: bool = False,
    ):
        super().__init__()
        self.prefix = prefix
        self.experts = Glm52MoEExpert(model_args, tp_size)
        self.shared_experts = Glm52MoESharedExpert(model_args, tp_size)
        self.all_reduce = AllReduce()
        num_experts = model_args.n_routed_experts
        self.gate = MoeGating("", model_args.num_experts_per_tok, torch.bfloat16, model_args.hidden_size, num_experts, with_bias = True)
        self._alignment_tensors: dict[str, Tensor] = {}

    def forward(self, hidden_states: Tensor) -> Tensor:
        topk_out, expert_idx_out, norm_out = self.gate(hidden_states)
        canonical_ids, order = torch.sort(expert_idx_out.to(torch.int32), dim=-1)
        self._alignment_tensors = {
            "moe_router_logits": self.gate._alignment_router_logits,
            "moe_topk_ids": canonical_ids,
            "moe_topk_weights": torch.gather(topk_out, -1, order.long()),
        }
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
            tp_size: int = 1,
            tp_rank: int = 0,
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
                model_args, tp_size, prefix=f"{prefix}.mlp",
                quantized=model_args.quantized,
            )
        else:
            self.mlp = Glm52DenseMLP(
                hidden_size=model_args.hidden_size,
                intermediate_size=model_args.intermediate_size,
                prefix=f"{prefix}.mlp",
                quantized=model_args.quantized,
                tp_size=tp_size,
                tp_rank=tp_rank,
            )
        # References captured at Native-equivalent mathematical boundaries.
        # They point at graph buffers and are materialized after graph.run().
        self._semantic_dump_tensors: dict[str, Tensor] = {}

    def forward(self, forward_batch_info:ForwardBatchInfo, positions, hidden_state, residual, prev_topk_indices=None):
        # Tag all ops captured inside this layer with a ``layer{N}`` stage label
        # so their output tensors can be dumped per-layer after ``graph.run()``.
        _layer_token = _set_layer_id(f"layer{self.layer_idx}")
        try:
            semantic = {
                "input_decoderLayerOp": hidden_state,
                "input_inputLayernormOp": hidden_state,
            }
            if residual is not None:
                semantic["residual_input_decoderLayerOp"] = residual
            # ① input_layernorm: 对输入做 RMSNorm + residual 融合
            #    第一层 residual=None 用单独 RMSNorm; 后续层用融合 AddRmsNorm
            hidden_state, residual = self.input_layernorm(hidden_state, residual)
            semantic["output_inputLayernormOp"] = hidden_state
            semantic["residual_after_inputLayernormOp"] = residual
            semantic["input_selfAttnOp"] = hidden_state

            hidden_state, topk_indices = self.self_attn(
                forward_batch_info,
                hidden_state,
                prev_topk_indices=prev_topk_indices,
            )
            computed_attention_output = hidden_state
            semantic.update(self.self_attn._alignment_tensors)
            if topk_indices is not None:
                semantic["output_selfAttnTopkIndicesOp"] = topk_indices

            # Validation-only boundary injection.  Keep the real attention in
            # the graph (including cache/indexer side effects), but allow a
            # trusted Native tensor to drive the remainder of a selected
            # layer while attention accuracy is investigated independently.
            overrides = getattr(
                forward_batch_info, "attention_output_overrides", None
            )
            override = overrides.get(self.layer_idx) if overrides else None
            if override is not None:
                if override.shape != computed_attention_output.shape:
                    raise ValueError(
                        "attention output override shape mismatch for "
                        f"layer {self.layer_idx}: expected "
                        f"{tuple(computed_attention_output.shape)}, got "
                        f"{tuple(override.shape)}"
                    )
                if override.dtype != computed_attention_output.dtype:
                    raise ValueError(
                        "attention output override dtype mismatch for "
                        f"layer {self.layer_idx}: expected "
                        f"{computed_attention_output.dtype}, got "
                        f"{override.dtype}"
                    )
                if override.device != computed_attention_output.device:
                    raise ValueError(
                        "attention output override device mismatch for "
                        f"layer {self.layer_idx}: expected "
                        f"{computed_attention_output.device}, got "
                        f"{override.device}"
                    )
                semantic["computed_output_selfAttnOp"] = computed_attention_output
                hidden_state = override
                semantic["attention_output_override"] = override
            semantic["output_selfAttnOp"] = hidden_state

            # ③ post_attention_layernorm: 对注意力输出做 RMSNorm + residual 融合
            semantic["input_postAttnLayernormOp"] = hidden_state
            hidden_state, residual = self.post_attention_layernorm(hidden_state, residual)
            semantic["output_postAttnLayernormOp"] = hidden_state
            semantic["residual_after_postAttnLayernormOp"] = residual

            # ④ mlp: 前馈网络 (Dense MLP 或 MoE)
            mlp_overrides = getattr(forward_batch_info, "mlp_input_overrides", None)
            mlp_override = (
                mlp_overrides.get(self.layer_idx) if mlp_overrides else None
            )
            if mlp_override is not None:
                if (
                    mlp_override.shape != hidden_state.shape
                    or mlp_override.dtype != hidden_state.dtype
                    or mlp_override.device != hidden_state.device
                ):
                    raise ValueError(
                        "MLP input override metadata mismatch for layer "
                        f"{self.layer_idx}: computed="
                        f"(shape={tuple(hidden_state.shape)}, "
                        f"dtype={hidden_state.dtype}, device={hidden_state.device}), "
                        f"override=(shape={tuple(mlp_override.shape)}, "
                        f"dtype={mlp_override.dtype}, device={mlp_override.device})"
                    )
                semantic["computed_input_mlpOp"] = hidden_state
                hidden_state = mlp_override
                semantic["mlp_input_override"] = mlp_override
            semantic["input_mlpOp"] = hidden_state
            if isinstance(self.mlp, Glm52DenseMLP):
                gate_up_overrides = getattr(
                    forward_batch_info, "gate_up_output_overrides", None
                )
                swiglu_overrides = getattr(
                    forward_batch_info, "swiglu_output_overrides", None
                )
                hidden_state = self.mlp(
                    hidden_state,
                    gate_up_override=(
                        gate_up_overrides.get(self.layer_idx)
                        if gate_up_overrides
                        else None
                    ),
                    swiglu_override=(
                        swiglu_overrides.get(self.layer_idx)
                        if swiglu_overrides
                        else None
                    ),
                )
            else:
                hidden_state = self.mlp(hidden_state)
            semantic["output_mlpOp"] = hidden_state
            semantic.update(getattr(self.mlp, "_alignment_tensors", {}))

            # SGLang runs layer_communicator.postprocess_layer here.  Mega's
            # Dense MLP already owns the required TP reduction, so this is an
            # identity boundary, but exposing the same semantic names makes
            # the end of layer 0 directly comparable without using layer 1
            # as an indirect proxy.
            semantic["input_postprocessLayerOp"] = hidden_state
            semantic["output_postprocessLayerOp"] = hidden_state
            semantic["residual_output_postprocessLayerOp"] = residual
            self._semantic_dump_tensors = semantic

            return hidden_state, residual, topk_indices
        finally:
            _reset_layer_id(_layer_token)

            return hidden_state, residual, topk_indices

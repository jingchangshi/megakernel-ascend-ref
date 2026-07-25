from typing import List

import torch
import torch.nn as nn
from torch import Tensor

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.ops.registry import _get_capture_context
from pathlib import Path

from blockrt.ops.ascendc import blockrt_ops

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
from blockrt.constants import kernel_object_path
from blockrt.runtime.tracer import DAGCapture

from blockrt.models.glm_5_2.model_args import ModelArgsGLM5, ForwardBatchInfo
from blockrt.models.glm_5_2.modules.glm5_2_attention import MLAAttention

class RMSNorm(nn.Module):
    def __init__(self,
        hidden_size: int,
        eps: float = 1e-6,
        var_hidden_size: int | None = None,
        has_weight: bool = True,
        dtype: torch.dtype | None = None,
        )->None:
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        weight_dtype = dtype or torch.get_default_dtype()
        self.has_weight = has_weight
        self.weight = torch.ones(hidden_size, dtype=weight_dtype)
        if self.has_weight:
            self.weight = nn.Parameter(self.weight)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual == None:
            print("input_layernorm rms_norm", flush=True)
            x = torch.ops.mk_ascendc.rms_norm(x, self.weight, self.variance_epsilon)
            return x, x
        else:
            print("input_layernorm add_rms_norm", flush=True)
            x, residual, __ = torch.ops.mk_ascendc.add_rms_norm(x, residual, self.weight, self.variance_epsilon)
            return x, residual

class Glm52DecoderLayer:
    def __init__(self, model_args : ModelArgsGLM5, layer_id: int, weights_dict, is_moe_layer):
        '''
        todo:
        self.input_layernorm
        self.self_attn
        self.post_attention_layernorm
        '''
        self.input_layernorm = RMSNorm(model_args.hidden_size, model_args.rms_norm_eps, dtype=torch.bfloat16)
        self.post_attention_layernorm = RMSNorm(model_args.hidden_size, model_args.rms_norm_eps, dtype=torch.bfloat16)

        self.self_attn = MLAAttention(
            weights_dict=weights_dict,
            layer_id=layer_id,
            hidden_size=model_args.hidden_size,
            num_heads=model_args.num_attention_heads,
            q_lora_rank=model_args.q_lora_rank,
            kv_lora_rank=model_args.kv_lora_rank,
            qk_nope_head_dim=model_args.qk_nope_head_dim,
            qk_rope_head_dim=model_args.qk_rope_head_dim,
            v_head_dim=model_args.v_head_dim,
            index_n_heads=model_args.index_n_heads,
            index_head_dim=model_args.index_head_dim,
            index_topk=model_args.index_topk,
            index_topk_freq=model_args.index_topk_freq,
            index_skip_topk_offset=model_args.index_skip_topk_offset,
            eps=1e-6,
        )

    def forward(self, forward_batch_info:ForwardBatchInfo, positions, hidden_state, residual, prev_topk_indices=None):
        # ① input_layernorm: 对输入做 RMSNorm + residual 融合
        #    第一层 residual=None 用单独 RMSNorm; 后续层用融合 AddRmsNorm
        hidden_states, residual = self.input_layernorm(hidden_state, residual)

        # ② self_attn: MLA 注意力 (投影 + 稀疏索引 + 注意力 + 输出投影)
        hidden_states, topk_indices = self.self_attn(
            forward_batch_info,
            positions,
            hidden_states,
            prev_topk_indices=prev_topk_indices,
        )

        # ③ post_attention_layernorm: 对注意力输出做 RMSNorm + residual 融合
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)

        # ④ mlp: 前馈网络 (Dense MLP 或 MoE)
        hidden_states = self.mlp(hidden_states)

        return hidden_states, residual, topk_indices

    # def self_attn(self, forward_batch_info:ForwardBatchInfo, positions, hidden_states, llama_4_scaling):
    #     return hidden_states

    def mlp(self, hidden_states):
        return hidden_states
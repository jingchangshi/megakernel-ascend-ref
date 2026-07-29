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
from blockrt.models.glm_5_2.modules.glm5_2_attention import Glm52Attention

from python.blockrt.models.glm_5_2.layernorm import RMSNorm


class Glm52DecoderLayer(nn.Module):
    def __init__(self, model_args : ModelArgsGLM5, layer_id: int, weights_dict, is_moe_layer):
        '''
        todo:
        self.input_layernorm
        self.self_attn
        self.post_attention_layernorm
        '''
        super().__init__()
        self.input_layernorm = RMSNorm(model_args.hidden_size, model_args.rms_norm_eps, dtype=torch.bfloat16)
        self.post_attention_layernorm = RMSNorm(model_args.hidden_size, model_args.rms_norm_eps, dtype=torch.bfloat16)

        self.self_attn = Glm52Attention(
            model_args, layer_id, prefix=f"{prefix}.self_attn",
        )

    def forward(self, forward_batch_info:ForwardBatchInfo, positions, hidden_state, residual, prev_topk_indices=None):
        # ① input_layernorm: 对输入做 RMSNorm + residual 融合
        #    第一层 residual=None 用单独 RMSNorm; 后续层用融合 AddRmsNorm
        hidden_state, residual = self.input_layernorm(hidden_state, residual)

        # ② self_attn: MLA 注意力 (投影 + 稀疏索引 + 注意力 + 输出投影)
        hidden_state, topk_indices = self.self_attn(
            forward_batch_info,
            hidden_state,
            prev_topk_indices=prev_topk_indices,
        )

        # ③ post_attention_layernorm: 对注意力输出做 RMSNorm + residual 融合
        hidden_state, residual = self.post_attention_layernorm(hidden_state, residual)

        # ④ mlp: 前馈网络 (Dense MLP 或 MoE)
        hidden_state = self.mlp(hidden_state)

        return hidden_state, residual, topk_indices

    def mlp(self, hidden_states):
        return hidden_states
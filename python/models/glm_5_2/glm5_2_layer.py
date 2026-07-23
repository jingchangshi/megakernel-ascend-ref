from typing import List

import torch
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

from python.models.glm_5_2.model_args import ModelArgsGLM5, ForwardBatchInfo

class Glm52DecoderLayer:
    def __init__(self, model_args : ModelArgsGLM5, weights_dict, is_moe_layer):
        '''
        todo:
        self.input_layernorm
        self.self_attn
        self.post_attention_layernorm
        '''
        
    def forward(self, forward_batch_info:ForwardBatchInfo, positions, hidden_state, residual, llama_4_scaling = None):
        return hidden_state, residual
        '''
        todo:
        hidden_states, residual = self.input_layernorm.forward(hidden_states)
        hidden_states, residual = self.self_attn.forward(hidden_states, residual)
        hidden_states, residual = self.post_attention_layernorm.forward(hidden_states, residual)
        return hidden_states, residual
        '''
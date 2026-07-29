from typing import List

import torch
from torch import Tensor
import torch.nn as nn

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
import torch.distributed as dist
from blockrt.models.glm_5_2.glm5_2_layer import Glm52DecoderLayer
from python.blockrt.models.glm_5_2.layernorm import RMSNorm

class Embedding(nn.Module):
    def __init__(self, vocab_size, hidden_size):
        super().__init__()
        #self.weight = weights_dict["model.embed_tokens.weight"]
        self.weight = nn.Parameter(torch.ones((vocab_size, hidden_size), dtype = torch.bfloat16))
        print(f"{self.weight.shape=}")

    def forward(self, indices):
        return torch.ops.mk_ascendc.gather_v2(self.weight, indices)

class ParallelMatmul(nn.Module):
    def __init__(self, vocab_size, hidden_size):
        super().__init__()
        self.weight = nn.Parameter(torch.ones((vocab_size, hidden_size), dtype = torch.bfloat16))
        print(f"{self.weight.shape=}")
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

    def forward(self, hidden_states):

        lm_head_matmul = torch.ops.mk_ascendc.matmul_colmajor(hidden_states, self.weight)
        if self.world_size > 1:
            lm_head_result = torch.ops.mk_ascendc.all_gather(lm_head_matmul, dim=1)
        else:
            lm_head_result = lm_head_matmul
        return lm_head_result


class Glm52MegaModel(nn.Module):
    def __init__(self, model_args : ModelArgsGLM5, weights_dict):
        super().__init__()
        self.model_args = model_args
        self.weights_dict = weights_dict
        n_layers =  self.model_args.num_hidden_layers

        self.embed_tokens = Embedding(model_args.vocab_size, model_args.hidden_size)
        self.norm = RMSNorm(model_args.hidden_size)
        self.lm_head = ParallelMatmul(model_args.vocab_size, model_args.hidden_size)

        self.layers = []

        for i in range(0, n_layers):
            # 前first_k_dense_replace个dense, 其余MOE
            if i < self.model_args.first_k_dense_replace:
                self.layers.append(Glm52DecoderLayer(model_args, self.weights_dict, is_moe_layer = False))
            else:
                self.layers.append(Glm52DecoderLayer(model_args, self.weights_dict, is_moe_layer = True))

    def forward(self, forward_batch_info:ForwardBatchInfo, input_ids:torch.Tensor, positions, intermediate_tensors, inputs_embeds = None):
        if inputs_embeds is None:
            print("inputs_embeds is None!")
            hidden_state = self.embed_tokens.forward(input_ids)
        else:
            print("inputs_embeds is not None!")
            hidden_state = inputs_embeds

        if intermediate_tensors is not None:
            hidden_state = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        else:
            residual = None

        topk_indices = None
        for layer in self.layers:
            print("layer is ", layer, flush=True)
            hidden_state, residual, topk_indices = layer.forward(
                forward_batch_info, positions, hidden_state, residual, prev_topk_indices=topk_indices
            )
        residual = hidden_state # stub-only
        hidden_state, residual = self.norm.forward(hidden_state, residual)
        hidden_state = self.lm_head.forward(hidden_state)
        return hidden_state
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
from python.models.glm_5_2.model_args import DistConfig
from python.models.glm_5_2.glm5_2_layer import Glm52DecoderLayer

class Glm52Embedding:
    def __init__(self, weights_dict):
        self.weight = weights_dict["model.embed_tokens.weight"]
        print(f"{self.weight.shape=}")

    def forward(self, indices):
        return torch.ops.mk_ascendc.gather_v2(self.weight, indices)

class Glm52EmbeddingFake:
    def __init__(self, weights_dict):
        self.weight = torch.ones((1, 6144), dtype = torch.bfloat16).npu()
    def forward(self, indices):
        return torch.ops.mk_ascendc.matmul(indices, self.weight)

class Glm52LmHead:
    def __init__(self, model_args : ModelArgsGLM5, weight_dict ):
        self.layernormWeight = weight_dict["model.embed_tokens.weight"]
        self.lmHeadWeight = weight_dict["model.embed_tokens.weight"]
    def forward(self, hidden_states, residual):
        return hidden_states
        '''
        todo:
        normOutput, residual, rstd = torch.ops.mk_ascendc.add_rms_norm(hidden_states, residual, self.layernormWeight)
        lmHeadMatmul = torch.ops.mk_ascendc.matmul(normOutput,self.layernormWeight)
        lmHeadResult = torch.ops.mk_ascendc.all_gather(lmHeadMatmul)
        return lmHeadResult
        
        '''

class Glm52MegaModel:
    def __init__(self, model_args : ModelArgsGLM5, weights_dict):
        self.model_args = model_args
        self.weights_dict = weights_dict
        self.embedding = Glm52Embedding(self.weights_dict)
        self.lmhead = Glm52LmHead(model_args, self.weights_dict)

        self.layers = []

        n_layers =  self.model_args.n_layers
        for i in range(0, n_layers):
            # 前first_k_dense_replace个dense, 其余MOE
            if i < self.model_args.n_dense_layers:
                self.layers.append(Glm52DecoderLayer(model_args, self.weights_dict, is_moe_layer = False))
            else:
                self.layers.append(Glm52DecoderLayer(model_args, self.weights_dict, is_moe_layer = True))

    def forward(self, forward_batch_info:ForwardBatchInfo, input_ids:torch.Tensor, positions, intermediate_tensors, inputs_embeds = None):
        if inputs_embeds is None:
            print("inputs_embeds is None!")
            hidden_state = self.embedding.forward(input_ids)
        else:
            print("inputs_embeds is not None!")
            hidden_state = inputs_embeds

        if intermediate_tensors is not None:
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        else:
            residual = None

        for layer in self.layers:
            hidden_state, residual = layer.forward(forward_batch_info, positions, hidden_state, residual)
        hidden_state = self.lmhead.forward(hidden_state, residual)
        return hidden_state
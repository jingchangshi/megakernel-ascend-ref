from dataclasses import dataclass

import torch
import torch_npu
from blockrt.runtime.tracer import DAGCapture

from blockrt.models.glm_5_2.glm5_2_model import Glm52MegaModel
from blockrt.models.glm_5_2.model_args import ModelArgsGLM5, ForwardBatchInfo

class Glm52MegaKernel:
    def __init__(self, model_args: ModelArgsGLM5, weight_dict):
        self.model = Glm52MegaModel(model_args, weight_dict)
        self.weight_dict = weight_dict
        self.outs = None
        self.device_id = torch.npu.current_device()

    def __capture(self, forward_batch_info:ForwardBatchInfo, input_ids:torch.Tensor, positions, intermediate_tensors, inputs_embeds = None):
        with DAGCapture() as cap:
            self.outs = self.model.forward(forward_batch_info, input_ids, positions, intermediate_tensors, inputs_embeds)
        #print(f"{cap._nodes=}")
        graph = cap.build(device_id=self.device_id)
        return graph

    def forward(self, forward_batch_info:ForwardBatchInfo, input_ids, positions, intermediate_tensors, inputs_embeds=None):
        graph = self.__capture(forward_batch_info, input_ids, positions, intermediate_tensors, inputs_embeds)
        # run内部直接获取并使用当前stream
        graph.run()
        return self.outs
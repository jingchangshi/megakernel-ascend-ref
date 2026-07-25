from dataclasses import dataclass

import torch
import torch_npu
from blockrt.runtime.tracer import DAGCapture

from blockrt.models.glm_5_2.glm5_2_model import Glm52MegaModel
from blockrt.models.glm_5_2.model_args import ModelArgsGLM5, ForwardBatchInfo
from blockrt.models.model_cache import compute_graph_cache_key, ModelCache, GraphCacheKey

class Glm52MegaKernel:
    def __init__(self, model_args: ModelArgsGLM5, weight_dict):
        with torch.device(torch.npu.current_stream().device):
            self.model = Glm52MegaModel(model_args, weight_dict)
        self.weight_dict = weight_dict
        self.outs = None
        self.device_id = torch.npu.current_device()
        self.param_dict = dict(self.model.named_parameters())
        self.model_cache = ModelCache()
        print(f"[Glm52MegaKernel]{self.param_dict=}", flush=True)

    def __capture(self, forward_batch_info:ForwardBatchInfo, input_ids:torch.Tensor, positions, intermediate_tensors, inputs_embeds = None):
        with DAGCapture() as cap:
            self.outs = self.model.forward(forward_batch_info, input_ids, positions, intermediate_tensors, inputs_embeds)
        #print(f"{cap._nodes=}")
        graph = cap.build(device_id=self.device_id)
        return graph

    def forward(self, forward_batch_info:ForwardBatchInfo, input_ids, positions, intermediate_tensors, inputs_embeds=None):
        graph_cache_key = compute_graph_cache_key(forward_batch_info, input_ids)
        graph = self.model_cache.get_graph(graph_cache_key)
        if graph is None:
            print("[forward]rebuild graph")
            graph = self.__capture(forward_batch_info, input_ids, positions, intermediate_tensors, inputs_embeds)
        else:
            print("[forward]use exist graph")
        # run内部直接获取并使用当前stream
        graph.run()
        return self.outs
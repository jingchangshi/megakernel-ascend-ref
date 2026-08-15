from dataclasses import dataclass

import torch
import torch_npu
from blockrt.runtime.tracer import DAGCapture

from blockrt.models.glm_5_2.glm5_2_model import Glm52MegaModel
from blockrt.models.glm_5_2.model_args import ModelArgsGLM5, ForwardBatchInfo
from blockrt.models.model_cache import compute_graph_cache_key, ModelCache, GraphCacheKey

class Glm52MegaKernel:
    def __init__(self, model_args: ModelArgsGLM5, weight_dict, tp_size: int = 1, tp_rank: int = 0):
        self.weight_dict = weight_dict
        self.outs = None
        self.device_id = torch.npu.current_device()
        self.model_cache = ModelCache()
        with torch.device("meta"):
            self.model = Glm52MegaModel(model_args, weight_dict, tp_size=tp_size, tp_rank=tp_rank)
        self.param_dict = dict(self.model.named_parameters())
        with torch.device(torch.npu.current_stream().device):
            self.load_weights(weight_dict)

    def __capture(self, forward_batch_info:ForwardBatchInfo, input_ids:torch.Tensor, positions, intermediate_tensors, inputs_embeds = None):
        with DAGCapture() as cap:
            self.outs = self.model.forward(forward_batch_info, input_ids, positions, intermediate_tensors, inputs_embeds)
        #print(f"{cap._nodes=}")
        num_experts = getattr(self.model.model_args, 'n_routed_experts', 0)
        skip_steps = 2 if num_experts else 0  # up_gate → swiglu → down_proj: skip 2 on inactive
        graph = cap.build(device_id=self.device_id,
                          callback="libskip_inactive_callback.so",
                          num_experts=num_experts,
                          skip_steps=skip_steps)
        return graph

    def forward(self, forward_batch_info:ForwardBatchInfo, input_ids, positions, intermediate_tensors, inputs_embeds=None):
        graph_cache_key = compute_graph_cache_key(forward_batch_info, input_ids)
        graph = self.model_cache.get_graph(graph_cache_key)
        if graph is None:
            print("[forward]rebuild graph", flush = True)
            graph = self.__capture(forward_batch_info, input_ids, positions, intermediate_tensors, inputs_embeds)
            self.model_cache.insert_graph(graph_cache_key, graph)
            torch.npu.synchronize()
            print("[forward]cached graph", flush=True)
        else:
            print("[forward]use exist graph", flush=True)
        # run内部直接获取并使用当前stream
        graph.run()
        return self.outs

    def load_weights(self, weights_dict) -> None:
        weight_keys = weights_dict.keys()
        new_sd = {}
        for key, meta_t in self.model.state_dict().items():
            if key in weight_keys:
                weight = weights_dict[key]
                if meta_t.shape != weight.shape:
                    print(f"weight for {key} shape miss-match:{meta_t.shape=} vs {weight.shape=}",flush=True)
                    new_sd[key] = torch.ones(meta_t.shape, dtype = meta_t.dtype)
                elif meta_t.dtype != weight.dtype:
                    print(f"weight for {key} dtype miss-match:{meta_t.dtype=} vs {weight.dtype=}",flush=True)
                    new_sd[key] = torch.ones(meta_t.shape, dtype = meta_t.dtype)
                else:
                    print(f"weight for {key} ok!")
                    new_sd[key] = weight
            else:
                print(f"weight for {key} not found!")
                new_sd[key] = torch.ones(meta_t.shape, dtype = meta_t.dtype)
            print(f"{new_sd[key].device=}",flush=True)
        # assign=True后不做数据拷贝和buffer申请
        self.model.load_state_dict(new_sd, assign=True)
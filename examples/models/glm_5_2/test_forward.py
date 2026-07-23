import sys
import torch
import torch_npu
import torch.distributed as dist
from blockrt.models.glm_5_2.glm5_2 import Glm52MegaKernel
from blockrt.models.glm_5_2.weight_loader import load_glm5_2_weights
from blockrt.models.glm_5_2.model_args import ModelArgsGLM5, ForwardBatchInfo

MODEL_PATH = "/mnt/weights/GLM-5-mxw4a8-mtp/"
NUM_TOKENS = 64
DEVICE_ID = 3
TP_SIZE = 1

def main():
    modle_args = ModelArgsGLM5()
    device_name = "npu:" + str(DEVICE_ID)
    device = torch.device(device_name)
    torch.npu.set_device(device)

    dist.init_process_group(
        backend = "hccl",
        init_method="tcp://127.0.0.0:8086",
        rank = 0,
        world_size = TP_SIZE
    )

    glm52_weight = load_glm5_2_weights(MODEL_PATH, device = device_name)
    glm5_mega = Glm52MegaKernel(modle_args, glm52_weight)
    num_tokens = NUM_TOKENS
    input_ids = torch.full((num_tokens,), 1, dtype=torch.int32).npu()
    positions = torch.arange(num_tokens, dtype=torch.int64).npu()
    intermediate_tensors = None
    inputs_embeds = None
    forward_batch_info = None#ForwardBatchInfo()
    print(f"{input_ids.shape=}")
    output = glm5_mega.forward(forward_batch_info, input_ids, positions, intermediate_tensors, inputs_embeds)
    torch.npu.synchronize()
    print(f"{output.shape=}")
    print(f"{output=}")

if __name__ == "__main__":
    sys.exit(main())
"""GLM5.2 forward test with TP support.

Single-process (TP=1):
    python test_forward.py

Multi-process TP2 (run in separate terminals):
    python test_forward.py --tp_size 2 --rank 0 --device_id 0
    python test_forward.py --tp_size 2 --rank 1 --device_id 1
"""

import argparse
import sys
import torch
import torch_npu
import torch.distributed as dist
from blockrt.models.glm_5_2.glm5_2 import Glm52MegaKernel
from blockrt.models.glm_5_2.weight_loader import load_glm5_2_weights
from blockrt.models.glm_5_2.model_args import ModelArgsGLM5, ForwardBatchInfo
from blockrt.dist.utils import init_shemm

MODEL_PATH = "/mnt/weights/GLM-5-mxw4a8-mtp/"
NUM_TOKENS = 8


def main():
    parser = argparse.ArgumentParser(description="GLM5.2 forward test")
    parser.add_argument("--tp_size", type=int, default=1, help="Tensor parallelism degree")
    parser.add_argument("--rank", type=int, default=0, help="Rank within TP group")
    parser.add_argument("--device_id", type=int, default=None,
                        help="NPU device ID (defaults to rank %% available_devices)")
    args = parser.parse_args()

    tp_size = args.tp_size
    rank = args.rank

    # ── Device setup ─────────────────────────────────────────────────────
    num_devices = torch.npu.device_count()
    device_id = args.device_id if args.device_id is not None else rank % num_devices
    device = torch.device(f"npu:{device_id}")
    torch.npu.set_device(device)
    print(f"[rank {rank}/{tp_size}] device=npu:{device_id}  num_devices={num_devices}", flush=True)

    # ── Distributed init ─────────────────────────────────────────────────
    dist.init_process_group(
        backend="hccl",
        init_method="tcp://127.0.0.1:8087",
        rank=rank,
        world_size=tp_size,
    )
    init_shemm(rank, tp_size)

    # ── Load weights (TP2 splits weights by rank) ───────────────────────
    modle_args = ModelArgsGLM5()
    modle_args.tp_size = tp_size
    modle_args.tp_rank = rank

    glm52_weight = load_glm5_2_weights(
        MODEL_PATH,
        model_args=modle_args,
        device=str(device),
        tp_size=tp_size,
        tp_rank=rank,
    )

    # ── Create model ─────────────────────────────────────────────────────
    glm5_mega = Glm52MegaKernel(modle_args, glm52_weight)

    # ── Forward ──────────────────────────────────────────────────────────
    num_tokens = NUM_TOKENS
    input_ids = torch.full((num_tokens,), 1, dtype=torch.int32).npu()
    positions = torch.arange(num_tokens, dtype=torch.int64).npu()
    intermediate_tensors = None
    inputs_embeds = None
    forward_batch_info = None  # ForwardBatchInfo()

    print(f"[rank {rank}] {input_ids.shape=}", flush=True)
    output = glm5_mega.forward(
        forward_batch_info, input_ids, positions,
        intermediate_tensors, inputs_embeds,
    )
    torch.npu.synchronize()
    print(f"[rank {rank}] {output.shape=}", flush=True)
    print(f"[rank {rank}] {output=}", flush=True)


if __name__ == "__main__":
    sys.exit(main())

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
import numpy as np
import time

MODEL_PATH = "/mnt/share/weights/GLM-5-mxw4a8-mtp/"
NUM_TOKENS = 8
ROPE_HEAD_DIM = 64
BLOCK_NUM = 128
BLOCK_SIZE = 128
BLOCK_DTILE = 656

def main():
    parser = argparse.ArgumentParser(description="GLM5.2 forward test")
    parser.add_argument("--tp_size", type=int, default=1, help="Tensor parallelism degree")
    parser.add_argument("--rank", type=int, default=0, help="Rank within TP group")
    parser.add_argument("--device_id", type=int, default=3,
                        help="NPU device ID (defaults to rank %% available_devices)")
    parser.add_argument("--num_layers", type=int, default=20,
                        help="Number of transformer layers to build")
    parser.add_argument("--iterations", type=int, default=30,
                        help="Number of forward iterations")
    parser.add_argument("--batch-size", type=int, default=NUM_TOKENS,
                        help="Number of input tokens in the synthetic execution batch")
    parser.add_argument("--print_output", action="store_true",
                        help="Print the full output tensor after each iteration")
    parser.add_argument(
        "--weights",
        choices=("synthetic", "real"),
        default="synthetic",
        help=("synthetic skips checkpoint I/O for fast execution smoke tests; "
              "real loads MODEL_PATH for numerical validation"),
    )
    parser.add_argument("--dump", action="store_true", help="Dump layer outputs")
    args = parser.parse_args()

    dump_enable = args.dump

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
        init_method="tcp://127.0.0.1:8884",
        rank=rank,
        world_size=tp_size,
    )
    init_shemm(rank, tp_size)

    # ── Load weights (TP2 splits weights by rank) ───────────────────────
    modle_args = ModelArgsGLM5()
    modle_args.num_hidden_layers = args.num_layers
    num_layers = modle_args.num_hidden_layers
    print(
        f"[rank {rank}] num_layers={args.num_layers} iterations={args.iterations}",
        flush=True,
    )

    if args.weights == "real":
        print(f"[rank {rank}] loading real weights from {MODEL_PATH}", flush=True)
        glm52_weight = load_glm5_2_weights(
            MODEL_PATH,
            model_args=modle_args,
            device=str(device),
            tp_size=tp_size,
            tp_rank=rank,
        )
    else:
        print(
            f"[rank {rank}] using uninitialized synthetic weights "
            "(execution validation only)",
            flush=True,
        )
        glm52_weight = None

    # ── Create model ─────────────────────────────────────────────────────
    glm5_mega = Glm52MegaKernel(modle_args, glm52_weight, tp_size=tp_size, tp_rank=rank)

    # ── Forward ──────────────────────────────────────────────────────────
    num_tokens = args.batch_size
    input_ids = torch.full((num_tokens,), 1, dtype=torch.int32).npu()
    positions = torch.arange(num_tokens, dtype=torch.int64).npu()
    intermediate_tensors = None
    inputs_embeds = None
    forward_batch_info = ForwardBatchInfo
    forward_batch_info.attention_output_overrides = None
    forward_batch_info.mlp_input_overrides = None
    forward_batch_info.gate_up_output_overrides = None
    forward_batch_info.swiglu_output_overrides = None
    forward_batch_info.mla_cos_cache = torch.empty((num_tokens, ROPE_HEAD_DIM), dtype=torch.bfloat16).npu()
    forward_batch_info.mla_sin_cache = torch.empty((num_tokens, ROPE_HEAD_DIM), dtype=torch.bfloat16).npu()
    # k_cache / v_cache: per-layer lists (ForwardBatchInfo.k_cache: list[Tensor]).
    # Each layer's Glm52Attention.prepare_attn indexes k_cache[self.layer_id].
    forward_batch_info.k_cache = [
        torch.empty((BLOCK_NUM, BLOCK_SIZE, 1, BLOCK_DTILE), dtype=torch.float8_e4m3fn).npu()
        for _ in range(num_layers)
    ]
    forward_batch_info.v_cache = [
        torch.empty((BLOCK_NUM, BLOCK_SIZE, 1, BLOCK_DTILE), dtype=torch.float8_e4m3fn).npu()
        for _ in range(num_layers)
    ]
    forward_batch_info.slot_mapping = torch.arange(4, 4 + num_tokens, 1).reshape(num_tokens, 1).to(torch.int64).npu()
    # Per-token base indexer RoPE values: [cos(32), sin(32)].
    forward_batch_info.index_cos_sin_cache = torch.empty(
        (num_tokens, 64), dtype=torch.bfloat16
    ).npu()
    forward_batch_info.index_rope_positions = torch.arange(
        num_tokens, dtype=torch.int64
    ).npu()
    forward_batch_info.q_seq_len = torch.from_numpy(np.array([num_tokens])).to(torch.int32).npu()
    forward_batch_info.kv_seq_len = torch.from_numpy(np.array([4 + num_tokens])).to(torch.int32).npu()
    block_table = np.zeros((1, BLOCK_NUM), dtype=np.int32) - 1
    block_table[0, 0] = 0
    forward_batch_info.block_tables = torch.from_numpy(block_table).npu()
    # index_k_buffer / index_k_scale_buffer: per-layer lists (ForwardBatchInfo
    # fields are list[Tensor]).  DSAIndexer.forward indexes by self.layer_id.
    forward_batch_info.index_k_buffer = [
        torch.empty(BLOCK_NUM * BLOCK_SIZE, 128, dtype=torch.float8_e4m3fn).npu()
        for _ in range(num_layers)
    ]
    forward_batch_info.index_k_scale_buffer = [
        torch.empty(BLOCK_NUM * BLOCK_SIZE, 1, dtype=torch.float32).npu()
        for _ in range(num_layers)
    ]

    print(f"[rank {rank}] {input_ids.shape=}", flush=True)
    for i in range(args.iterations):
        print(f"[rank {rank}] forward iteration {i + 1}/{args.iterations} begin", flush=True)
        torch.npu.synchronize()
        start = time.perf_counter_ns()
        output = glm5_mega.forward(
            forward_batch_info, input_ids, positions,
            intermediate_tensors, inputs_embeds,
        )
        torch.npu.synchronize()
        end = time.perf_counter_ns()
        elapsed_ms = (end - start) / 1_000_000
        print(f"[rank {rank}] forward iteration {i + 1}/{args.iterations} end, spend time: {elapsed_ms:.2f} ms", flush=True)
        print(f"[rank {rank}] {output.shape=}", flush=True)
        if args.print_output:
            print(f"[rank {rank}] {output=}", flush=True)
    print(f"[rank {rank}] {output.shape=}", flush=True)
    if args.print_output:
        print(f"[rank {rank}] {output=}", flush=True)
    if dump_enable:
        glm5_mega.dump_layer_outputs("./mk_dump")


if __name__ == "__main__":
    sys.exit(main())

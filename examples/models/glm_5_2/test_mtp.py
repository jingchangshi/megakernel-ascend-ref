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
from blockrt.models.glm_5_2.modules.glm5_2_mtp import (
    Glm52MTPModel,
    Glm52MTPProposer,
    _MTPTestTP1Embedding,
    build_mtp_first_pass_input_ids,
    build_mtp_next_batch_infos
)
from dataclasses import replace
from blockrt.models.glm_5_2.modules.glm5_2_mtp_graph import Glm52MTPGraphRunner
MODEL_PATH = "/mnt/share/weights/GLM-5-mxw4a8-mtp/"
NUM_TOKENS = 1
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
    # parser.add_argument("--dump", type=bool, default=False, help="Dump layer outputs")
    parser.add_argument("--num-spec-steps", type=int, default=7)
    args = parser.parse_args()

    # dump_enable = tp_size = args.dump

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
        init_method="tcp://127.0.0.1:43435",
        rank=rank,
        world_size=tp_size,
    )
    init_shemm(rank, tp_size)

    # ── Load weights (TP2 splits weights by rank) ───────────────────────
    modle_args = ModelArgsGLM5()
    mtp_layers = modle_args.num_nextn_predict_layers

    # glm52_weight = load_glm5_2_weights(
    #     MODEL_PATH,
    #     model_args=modle_args,
    #     device=str(device),
    #     tp_size=tp_size,
    #     tp_rank=rank,
    # )


    # ── Create model ─────────────────────────────────────────────────────
    # glm5_mega = Glm52MegaKernel(modle_args, glm52_weight, tp_size=tp_size, tp_rank=rank)
    with torch.device(torch.npu.current_stream().device):  
        mtp_model = Glm52MTPModel(modle_args, tp_size, rank)
        embed_tokens = _MTPTestTP1Embedding(modle_args.vocab_size, modle_args.hidden_size, 1, 0,)
        proposer = Glm52MTPProposer(mtp_model, embed_tokens)
        mtp_graph_runner = Glm52MTPGraphRunner(
            proposer,
            device_id=torch.npu.current_device(),
            num_experts=modle_args.n_routed_experts,
        )

    # ── Forward ──────────────────────────────────────────────────────────
    # num_tokens = NUM_TOKENS
    # input_ids = torch.full((num_tokens,), 1, dtype=torch.int32).npu()
    # positions = torch.arange(num_tokens, dtype=torch.int64).npu()
    # intermediate_tensors = None
    # inputs_embeds = None
    # block_table = np.zeros((1, BLOCK_NUM), dtype=np.int32) - 1
    # block_table[0, 0] = 0
    # forward_batch_infos = []
    # for _ in range(7):
    #     forward_batch_info = ForwardBatchInfo(
    #         mla_cos_cache = torch.empty((NUM_TOKENS, ROPE_HEAD_DIM), dtype=torch.bfloat16).npu(),
    #         mla_sin_cache = torch.empty((NUM_TOKENS, ROPE_HEAD_DIM), dtype=torch.bfloat16).npu(),
    #         # k_cache / v_cache: per-layer lists (ForwardBatchInfo.k_cache: list[Tensor]).
    #         # Each layer's Glm52Attention.prepare_attn indexes k_cache[self.layer_id].
    #         k_cache = [
    #             torch.empty((BLOCK_NUM, BLOCK_SIZE, 1, BLOCK_DTILE), dtype=torch.float8_e4m3fn).npu()
    #             for _ in range(mtp_layers)
    #         ],
    #         v_cache = [
    #             torch.empty((BLOCK_NUM, BLOCK_SIZE, 1, BLOCK_DTILE), dtype=torch.float8_e4m3fn).npu()
    #             for _ in range(mtp_layers)
    #         ],
    #         slot_mapping = torch.arange(4, 4 + NUM_TOKENS, 1).reshape(NUM_TOKENS, 1).to(torch.int64).npu(),
    #         # Per-token base indexer RoPE values: [cos(32), sin(32)].
    #         index_cos_sin_cache = torch.empty(
    #             (NUM_TOKENS, 64), dtype=torch.bfloat16
    #         ).npu(),
    #         q_seq_len = torch.from_numpy(np.array([NUM_TOKENS])).to(torch.int32).npu(),
    #         kv_seq_len = torch.from_numpy(np.array([4 + NUM_TOKENS])).to(torch.int32).npu(),
    #         block_tables = torch.from_numpy(block_table).npu(),
    #         # index_k_buffer / index_k_scale_buffer: per-layer lists (ForwardBatchInfo
    #         # fields are list[Tensor]).  DSAIndexer.forward indexes by self.layer_id.
    #         index_k_buffer = [
    #             torch.empty(BLOCK_NUM * BLOCK_SIZE, 128, dtype=torch.float8_e4m3fn).npu()
    #             for _ in range(mtp_layers)
    #         ],
    #         index_k_scale_buffer = [
    #             torch.empty(BLOCK_NUM * BLOCK_SIZE, 1, dtype=torch.float32).npu()
    #             for _ in range(mtp_layers)
    #         ],
    #         num_blocks = BLOCK_NUM,
    #         sin_cos_cache=None,
    #         num_tokens=1,
    #         mask=None,
    #         index_rope_positions =torch.arange(num_tokens, dtype=torch.int64).npu()
    #     )
    #     forward_batch_infos.append(forward_batch_info)

    # #-------------next_info构造---------------------
    # token_indices_to_sample = torch.tensor([NUM_TOKENS - 1], dtype=torch.int64, device=device)
    # def rope_cache_builder(next_positions: torch.Tensor):
    #     rope_head_dim = modle_args.qk_rope_head_dim
    #     shape = (positions.numel(), rope_head_dim)
    #     cos = torch.ones(shape, dtype=torch.bfloat16, device=positions.device)
    #     sin = torch.zeros(shape, dtype=torch.bfloat16, device=positions.device)
    #     return cos, sin
    # # next_infos = build_mtp_next_batch_infos(
    # #     forward_batch_info,
    # #     positions,
    # #     token_indices_to_sample,
    # #     args.num_spec_steps,
    # #     block_size=BLOCK_SIZE,
    # #     rope_cache_builder=rope_cache_builder,
    # # )
    # target_hidden_states_cpu = (
    #     torch.randn(NUM_TOKENS, modle_args.hidden_size, dtype=torch.float32, device="cpu",) * 0.02
    # )
    # target_hidden_states = (target_hidden_states_cpu.to(dtype=torch.bfloat16).to(device=device).contiguous())
    
    # print(f"[rank {rank}] {input_ids.shape=}", flush=True)
    for i in range(0, 50) :
        #------------------------
        num_tokens = NUM_TOKENS
        input_ids = torch.full((num_tokens,), 1, dtype=torch.int32).npu()
        positions = torch.arange(num_tokens, dtype=torch.int64).npu()
        intermediate_tensors = None
        inputs_embeds = None
        block_table = np.zeros((1, BLOCK_NUM), dtype=np.int32) - 1
        block_table[0, 0] = 0
        forward_batch_infos = []
        for _ in range(7):
            forward_batch_info = ForwardBatchInfo(
                mla_cos_cache = torch.empty((NUM_TOKENS, ROPE_HEAD_DIM), dtype=torch.bfloat16).npu(),
                mla_sin_cache = torch.empty((NUM_TOKENS, ROPE_HEAD_DIM), dtype=torch.bfloat16).npu(),
                # k_cache / v_cache: per-layer lists (ForwardBatchInfo.k_cache: list[Tensor]).
                # Each layer's Glm52Attention.prepare_attn indexes k_cache[self.layer_id].
                k_cache = [
                    torch.empty((BLOCK_NUM, BLOCK_SIZE, 1, BLOCK_DTILE), dtype=torch.float8_e4m3fn).npu()
                    for _ in range(mtp_layers)
                ],
                v_cache = [
                    torch.empty((BLOCK_NUM, BLOCK_SIZE, 1, BLOCK_DTILE), dtype=torch.float8_e4m3fn).npu()
                    for _ in range(mtp_layers)
                ],
                slot_mapping = torch.arange(4, 4 + NUM_TOKENS, 1).reshape(NUM_TOKENS, 1).to(torch.int64).npu(),
                # Per-token base indexer RoPE values: [cos(32), sin(32)].
                index_cos_sin_cache = torch.empty(
                    (NUM_TOKENS, 64), dtype=torch.bfloat16
                ).npu(),
                q_seq_len = torch.from_numpy(np.array([NUM_TOKENS])).to(torch.int32).npu(),
                kv_seq_len = torch.from_numpy(np.array([4 + NUM_TOKENS])).to(torch.int32).npu(),
                block_tables = torch.from_numpy(block_table).npu(),
                # index_k_buffer / index_k_scale_buffer: per-layer lists (ForwardBatchInfo
                # fields are list[Tensor]).  DSAIndexer.forward indexes by self.layer_id.
                index_k_buffer = [
                    torch.empty(BLOCK_NUM * BLOCK_SIZE, 128, dtype=torch.float8_e4m3fn).npu()
                    for _ in range(mtp_layers)
                ],
                index_k_scale_buffer = [
                    torch.empty(BLOCK_NUM * BLOCK_SIZE, 1, dtype=torch.float32).npu()
                    for _ in range(mtp_layers)
                ],
                num_blocks = BLOCK_NUM,
                sin_cos_cache=None,
                num_tokens=1,
                mask=None,
                index_rope_positions =torch.arange(num_tokens, dtype=torch.int64).npu()
            )
            forward_batch_infos.append(forward_batch_info)
        #-------------------------------
        
        #-------------next_info构造---------------------
        token_indices_to_sample = torch.tensor([NUM_TOKENS - 1], dtype=torch.int64, device=device)
        def rope_cache_builder(next_positions: torch.Tensor):
            rope_head_dim = modle_args.qk_rope_head_dim
            shape = (positions.numel(), rope_head_dim)
            cos = torch.ones(shape, dtype=torch.bfloat16, device=positions.device)
            sin = torch.zeros(shape, dtype=torch.bfloat16, device=positions.device)
            return cos, sin
        # next_infos = build_mtp_next_batch_infos(
        #     forward_batch_info,
        #     positions,
        #     token_indices_to_sample,
        #     args.num_spec_steps,
        #     block_size=BLOCK_SIZE,
        #     rope_cache_builder=rope_cache_builder,
        # )
        target_hidden_states_cpu = (
            torch.randn(NUM_TOKENS, modle_args.hidden_size, dtype=torch.float32, device="cpu",) * 0.02
        )
        target_hidden_states = (target_hidden_states_cpu.to(dtype=torch.bfloat16).to(device=device).contiguous())
    
        output = mtp_graph_runner(
            first_batch_info=forward_batch_info,
            input_ids=input_ids,
            positions=positions,
            target_hidden_states=target_hidden_states,
            token_indices_to_sample=token_indices_to_sample,
            num_spec_steps=args.num_spec_steps,
            next_batch_infos=forward_batch_infos,
        )
        torch.npu.synchronize()
        print(f"[RUN DONE STEP:] {i}")
        print(f"[rank {rank}] {output.token_ids.cpu().tolist()}", flush=True)
        print(f"[rank {rank}] {output=}", flush=True)
    # if dump_enable:
    #     glm5_mega.dump_layer_outputs("./mk_dump")


if __name__ == "__main__":
    sys.exit(main())

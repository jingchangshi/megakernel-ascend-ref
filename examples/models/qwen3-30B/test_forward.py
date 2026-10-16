#!/usr/bin/env python3
"""
MegaKernel Qwen3-30B-A3B forward test.

Usage (in docker):
    source /home/x00464572/megakernel_dev/env.sh
    RANDOM_WEIGHTS=1 SCHEDULING_MODE=static NUM_LAYERS=1 python3 test_forward.py
    # Omit NUM_LAYERS for all 48 layers. Pretrained BF16 weights:
    MODEL_PATH=/path/to/Qwen3-30B-A3B SCHEDULING_MODE=static python3 test_forward.py
"""
import sys
import os
import json

# ── MEGA_KERNEL_HOME check (must be before any path resolution) ─────────────
# MEGA_KERNEL_HOME points to the build output directory (e.g. .../megakernel/output)
MK_HOME = os.environ.get("MEGA_KERNEL_HOME", "")
if not MK_HOME:
    print("FATAL: MEGA_KERNEL_HOME environment variable is not set.", file=sys.stderr)
    print("       export MEGA_KERNEL_HOME=/path/to/megakernel/output", file=sys.stderr)
    sys.exit(1)

# Initialize the selected ACL device before PyTorch creates device streams.
import acl
_acl_init_ret = acl.init()
_acl_device_ret = acl.rt.set_device(int(os.environ.get("DEVICE_ID", "14")))
if _acl_device_ret != 0:
    print(f"FATAL: acl.rt.set_device failed: {_acl_device_ret}", file=sys.stderr)
    sys.exit(1)

import torch
import torch_npu

# ── Config ──────────────────────────────────────────────────────────────────
MODEL_PATH = os.environ.get("MODEL_PATH", "/home/weights/Qwen3-30B-A3B")
DEVICE_ID = int(os.environ.get("DEVICE_ID", "14"))
TP_SIZE = int(os.environ.get("TP_SIZE", "1"))
RANK_ID = int(os.environ.get("RANK_ID", "0"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "1"))
if BATCH_SIZE < 1:
    raise ValueError("BATCH_SIZE must be positive")
RANDOM_WEIGHTS = os.environ.get("RANDOM_WEIGHTS", "0") == "1"
BENCHMARK_ONLY = os.environ.get("BENCHMARK_ONLY", "0") == "1"
SEQ_LEN = 1
KV_BLOCK_SIZE = 128
NUM_BLOCKS = BATCH_SIZE + 1  # one independent page per sequence, plus a spare


def load_model_config(model_path):
    """Load model parameters from config.json"""
    config_path = os.path.join(model_path, "config.json")
    if RANDOM_WEIGHTS and not os.path.isfile(config_path):
        cfg = dict(hidden_size=2048, num_experts=128, num_experts_per_tok=8,
                   moe_intermediate_size=768, head_dim=128, num_attention_heads=32,
                   num_key_value_heads=4, intermediate_size=6144, num_hidden_layers=48,
                   max_position_embeddings=40960, vocab_size=151936, rope_theta=1000000.0)
    else:
        with open(config_path, "r") as f:
            cfg = json.load(f)
    if os.environ.get("NUM_LAYERS"):
        layers = int(os.environ["NUM_LAYERS"])
        if not 1 <= layers <= cfg["num_hidden_layers"]:
            raise ValueError("NUM_LAYERS exceeds the model configuration")
        cfg["num_hidden_layers"] = layers
    head_dim = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    return {
        "hidden_size": cfg["hidden_size"],
        "num_experts": cfg["num_experts"],
        "num_experts_per_tok": cfg["num_experts_per_tok"],
        "moe_intermediate_size": cfg["moe_intermediate_size"],
        "head_dim": head_dim,
        "num_attention_heads": cfg["num_attention_heads"],
        "num_key_value_heads": cfg["num_key_value_heads"],
        "intermediate_size": cfg["intermediate_size"],
        "num_hidden_layers": cfg["num_hidden_layers"],
        "max_position_embeddings": cfg["max_position_embeddings"],
        "vocab_size": cfg["vocab_size"],
        "rope_theta": cfg.get("rope_theta", 10000.0),
    }


def generate_random_weights(cfg):
    """BF16 weights with the checkpoint's names and shapes; no files required."""
    from concurrent.futures import ThreadPoolExecutor
    import hashlib
    torch.set_num_threads(int(os.environ.get("CPU_THREADS", "8")))
    seed = int(os.environ.get("RANDOM_SEED", "20261012"))
    hidden, intermediate = cfg["hidden_size"], cfg["moe_intermediate_size"]
    weights = {}
    pending = {}
    workers = ThreadPoolExecutor(max_workers=int(os.environ.get("RANDOM_WORKERS", "8")))
    def make_tensor(name, shape, norm):
        if norm:
            return torch.ones(shape, dtype=torch.bfloat16)
        # Independent generators avoid serializing all 30B samples on one RNG
        # lock, and keep a layer's weights stable across NUM_LAYERS settings.
        name_seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
        generator = torch.Generator().manual_seed((name_seed + seed) % (1 << 63))
        return torch.randn(shape, dtype=torch.bfloat16, generator=generator).mul_(0.02)
    def add(name, shape, norm=False):
        pending[name] = workers.submit(make_tensor, name, shape, norm)
    add("model.embed_tokens.weight", (cfg["vocab_size"], hidden))
    add("lm_head.weight", (cfg["vocab_size"], hidden))
    add("model.norm.weight", (hidden,), norm=True)
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        for name in ("input_layernorm", "post_attention_layernorm"):
            add(f"{prefix}.{name}.weight", (hidden,), norm=True)
        for name, heads in (("q_proj", cfg["num_attention_heads"]),
                            ("k_proj", cfg["num_key_value_heads"]),
                            ("v_proj", cfg["num_key_value_heads"])):
            add(f"{prefix}.self_attn.{name}.weight", (heads * cfg["head_dim"], hidden))
        add(f"{prefix}.self_attn.o_proj.weight", (hidden, cfg["num_attention_heads"] * cfg["head_dim"]))
        for name in ("q_norm", "k_norm"):
            add(f"{prefix}.self_attn.{name}.weight", (cfg["head_dim"],), norm=True)
        add(f"{prefix}.mlp.gate.weight", (cfg["num_experts"], hidden))
        for expert in range(cfg["num_experts"]):
            expert_prefix = f"{prefix}.mlp.experts.{expert}"
            add(f"{expert_prefix}.gate_proj.weight", (intermediate, hidden))
            add(f"{expert_prefix}.up_proj.weight", (intermediate, hidden))
            add(f"{expert_prefix}.down_proj.weight", (hidden, intermediate))
        for name, future in pending.items():
            weights[name] = future.result()
        pending.clear()
        print(f"    Generated random weights: layer {layer}", flush=True)
    workers.shutdown()
    return weights


def _compute_inv_freq(base, dim):
    return 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))


def _compute_cos_sin_cache(base, max_position_embeddings, rotary_dim):
    """Reference: sglang qwen3_moe.py"""
    inv_freq = _compute_inv_freq(base, rotary_dim)
    t = torch.arange(max_position_embeddings, dtype=torch.float)
    freqs = torch.einsum("i,j -> ij", t, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    return torch.cat((cos, sin), dim=-1)


def main():
    print("=" * 60)
    print("MegaKernel Qwen3-30B-A3B forward test")
    print(f"DEVICE_ID={DEVICE_ID}  MODEL_PATH={MODEL_PATH}  TP_SIZE={TP_SIZE}  RANK_ID={RANK_ID}")
    print("=" * 60)

    # ── 1. Load model config ───────────────────────────────────────────────
    cfg = load_model_config(MODEL_PATH)
    print(f"[1] Model config: {json.dumps(cfg, indent=2)}")

    # ── 2. Init device ─────────────────────────────────────────────────────
    # ACL device was already initialized before torch import to avoid
    # CUDA/ACL driver conflict. Just create stream here.
    acl_stream, ret = acl.rt.create_stream()
    assert ret == 0, f"acl.rt.create_stream failed: {ret}"
    print(f"[2] ACL init OK  stream={acl_stream}")

    torch.npu.set_device(DEVICE_ID)

    # ── 2. megaInit ────────────────────────────────────────────────────────
    mega_pybind_dir = os.path.join(MK_HOME, "examples", "models", "qwen3-30B")
    if not os.path.isdir(mega_pybind_dir):
        print(f"FATAL: mega_pybind directory not found: {mega_pybind_dir}", file=sys.stderr)
        print(f"       MEGA_KERNEL_HOME={MK_HOME}", file=sys.stderr)
        print(f"       Did you run 'bash build.sh' first?", file=sys.stderr)
        sys.exit(1)
    sys.path.insert(0, mega_pybind_dir)
    import mega_pybind

    lib_cb_path = os.path.join(MK_HOME, "libskip_inactive_callback.so")
    if not os.path.isfile(lib_cb_path):
        print(f"FATAL: Callback library not found: {lib_cb_path}", file=sys.stderr)
        print(f"       Did you run 'bash build.sh' first?", file=sys.stderr)
        sys.exit(1)

    mega_pybind.init(
        lib_cb_path=lib_cb_path,
        mega_kernel_dir=MK_HOME,
        deviceID=DEVICE_ID,
        tp_size=TP_SIZE,
        rank_id=RANK_ID,
    )
    scheduling_mode = mega_pybind.scheduling_mode()
    print(f"[3] megaInit OK: scheduling_mode={scheduling_mode}")

    # ── 3. Load weights ────────────────────────────────────────────────────
    import time
    t0 = time.time()
    from safetensors.torch import load
    from glob import glob

    weights = {}
    shard_files = sorted(glob(os.path.join(MODEL_PATH, "model-*.safetensors")))
    if not shard_files and not RANDOM_WEIGHTS:
        raise FileNotFoundError(f"No BF16 model-*.safetensors found in {MODEL_PATH}")
    print(f"[4] Loading {len(shard_files)} weight shards ...")
    # Bypass mmap to avoid kernel COW/THP deadlock (kernel patch: "mm: do not install PMD mappings when handling a COW fault")
    if RANDOM_WEIGHTS:
        print("    RANDOM_WEIGHTS=1: functional debugging, not pretrained model accuracy")
        weights = generate_random_weights(cfg)
    else:
        def wanted(name):
            return (not name.startswith("model.layers.") or
                    int(name.split(".")[2]) < cfg["num_hidden_layers"])
        index_path = os.path.join(MODEL_PATH, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            with open(index_path) as f:
                weight_map = json.load(f)["weight_map"]
            needed_shards = {shard for name, shard in weight_map.items() if wanted(name)}
            shard_files = [path for path in shard_files if os.path.basename(path) in needed_shards]
        for path in shard_files:
            with open(path, "rb") as f:
                shard = load(f.read())
            weights.update((name, tensor) for name, tensor in shard.items() if wanted(name))
            del shard
            print(f"    Loaded {os.path.basename(path)}", flush=True)
    print(f"    Loaded {len(weights)} tensors ({time.time()-t0:.1f}s)")

    device_weights = {}
    keep_alive = {}  # Keep only needed NPU tensors alive to prevent GC freeing device memory
    total_bytes = 0

    # ── 4. Upload non-expert weights to NPU & collect expert weights per layer ─
    t1 = time.time()

    # Per-layer expert weight stacks: {layer_idx: {"gate_proj": {eid: bf16}, ...}}
    layer_expert_weights = {}

    for name, tensor in weights.items():
        is_expert_weight = name.startswith("model.layers.") and ".mlp.experts." in name
        if not is_expert_weight:
            # Upload non-expert weights to NPU
            tensor_npu = tensor.to(torch.bfloat16).npu()
            device_weights[name] = tensor_npu.data_ptr()
            total_bytes += tensor_npu.numel() * tensor_npu.element_size()
            keep_alive[name] = tensor_npu
        else:
            # Collect expert weights for batched nZ conversion (keep on CPU)
            parts = name.split(".")
            # parts: ['model', 'layers', '{layer}', 'mlp', 'experts', '{eid}', '{proj}', 'weight']
            if len(parts) >= 7:
                layer_idx = int(parts[2])
                expert_id = int(parts[5])
                proj_name = parts[6]
                if layer_idx not in layer_expert_weights:
                    layer_expert_weights[layer_idx] = {"gate_proj": {}, "up_proj": {}, "down_proj": {}}
                if proj_name in layer_expert_weights[layer_idx]:
                    layer_expert_weights[layer_idx][proj_name][expert_id] = tensor.to(torch.bfloat16)
    print(f"    Non-expert NPU upload: {time.time()-t1:.1f}s ({len(device_weights)} tensors, {total_bytes/1024/1024:.1f} MB)")

    # Fuse q/k/v_proj weights into qkv_proj for each layer
    # Qwen3 has separate q_proj, k_proj, v_proj but the graph uses fused qkv_proj
    # With TP: split q/k/v along dim0 (row) per rank
    t2 = time.time()
    q_heads_per_rank = cfg["num_attention_heads"] // TP_SIZE
    kv_heads_per_rank = cfg["num_key_value_heads"] // TP_SIZE
    head_dim = cfg["head_dim"]
    for i in range(cfg["num_hidden_layers"]):
        q_name = f"model.layers.{i}.self_attn.q_proj.weight"
        k_name = f"model.layers.{i}.self_attn.k_proj.weight"
        v_name = f"model.layers.{i}.self_attn.v_proj.weight"
        qkv_name = f"model.layers.{i}.self_attn.qkv_proj.weight"
        if q_name in weights and k_name in weights and v_name in weights:
            q = weights[q_name].to(torch.bfloat16)
            k = weights[k_name].to(torch.bfloat16)
            v = weights[v_name].to(torch.bfloat16)
            # TP row split
            q_rank = q[RANK_ID * q_heads_per_rank * head_dim : (RANK_ID + 1) * q_heads_per_rank * head_dim, :]
            k_rank = k[RANK_ID * kv_heads_per_rank * head_dim : (RANK_ID + 1) * kv_heads_per_rank * head_dim, :]
            v_rank = v[RANK_ID * kv_heads_per_rank * head_dim : (RANK_ID + 1) * kv_heads_per_rank * head_dim, :]
            qkv = torch.cat([q_rank, k_rank, v_rank], dim=0).npu()  # [qkv_dim_per_rank, hidden_size]
            device_weights[qkv_name] = qkv.data_ptr()
            keep_alive[qkv_name] = qkv
            total_bytes += qkv.numel() * qkv.element_size()
            # The graph consumes only the fused QKV tensor. Release duplicate
            # device projections while retaining CPU originals for reference.
            for name in (q_name, k_name, v_name):
                device_weights.pop(name, None)
                keep_alive.pop(name, None)

    # Also split o_proj per rank (column split on dim1)
    q_dim_per_rank = q_heads_per_rank * head_dim
    for i in range(cfg["num_hidden_layers"]):
        o_name = f"model.layers.{i}.self_attn.o_proj.weight"
        if o_name in weights:
            o_proj = weights[o_name].to(torch.bfloat16)
            o_proj_rank = o_proj[:, RANK_ID * q_dim_per_rank : (RANK_ID + 1) * q_dim_per_rank].npu()
            device_weights[o_name] = o_proj_rank.data_ptr()
            keep_alive[o_name] = o_proj_rank
            total_bytes += o_proj_rank.numel() * o_proj_rank.element_size()

    # Split lm_head per rank (row split on dim0)
    vs_per_rank = cfg["vocab_size"] // TP_SIZE
    if "lm_head.weight" in weights:
        lm_head = weights["lm_head.weight"].to(torch.bfloat16)
        lm_head_rank = lm_head[RANK_ID * vs_per_rank : (RANK_ID + 1) * vs_per_rank, :].npu()
        device_weights["lm_head.weight"] = lm_head_rank.data_ptr()
        keep_alive["lm_head.weight"] = lm_head_rank
    print(f"    QKV/o_proj/lm_head fusion+split: {time.time()-t2:.1f}s")

    # Fuse per-expert gate_proj + up_proj → w13_weight, down_proj → w2_weight
    # The kernel uses LayoutB = layout::nZ, so B data must be physically in nZ block layout.
    # We must manually convert each expert's weight to nZ format on the host,
    # then concatenate all experts' nZ buffers sequentially.
    #
    # nZ layout for [K, N] matrix (from catlass layout::nZ):
    #   Divide into 16x16 blocks: numKBlocks = ceil(K/16), numNBlocks = ceil(N/16)
    #   Block (ki, ni) offset: ki * numNBlocks * 256 + ni * 256
    #   Within each block: ColumnMajor (row_stride=1, col_stride=16)
    #   Element (k, n): ki * numNBlocks*256 + ni * 256 + (k%16) + (n%16)*16
    #
    # The kernel's gmGroupOffsetB = groupIdx * N * K (when TN=N, tileNId=0),
    # which equals groupIdx * nzCapacity(K, N) when K,N are multiples of 16.
    # This correctly points to each expert's nZ buffer in the sequential layout.
    t3 = time.time()

    def rowmajor_to_nz_batched(tensor_3d):
        """Convert a batch of RowMajor [E, K, N] tensors to nZ (FRACTAL_NZ) block layout.
        Returns a 1D bfloat16 tensor with all experts' nZ data concatenated sequentially.
        """
        E, K, N = tensor_3d.shape
        K_padded = ((K + 15) // 16) * 16
        N_padded = ((N + 15) // 16) * 16
        padded = torch.zeros(E, K_padded, N_padded, dtype=torch.float32)
        padded[:, :K, :N] = tensor_3d.float()
        num_k_blocks = K_padded // 16
        num_n_blocks = N_padded // 16
        # [E, ki, 16, ni, 16] → [E, ki, ni, 16, 16] = [E, ki, ni, ci, ri]
        blocks = padded.reshape(E, num_k_blocks, 16, num_n_blocks, 16)
        blocks = blocks.permute(0, 1, 3, 4, 2)  # [E, ki, ni, ci, ri]
        nz_data = blocks.reshape(-1).to(torch.bfloat16)
        return nz_data

    expert_weight_dim = cfg["moe_intermediate_size"]
    ewd_per_rank = expert_weight_dim // TP_SIZE
    hidden_size = cfg["hidden_size"]
    num_experts = cfg["num_experts"]
    any_moe_fused = False

    for layer_idx in range(cfg["num_hidden_layers"]):
        if layer_idx not in layer_expert_weights:
            continue
        ew = layer_expert_weights[layer_idx]
        expert_gate_proj = ew["gate_proj"]
        expert_up_proj = ew["up_proj"]
        expert_down_proj = ew["down_proj"]
        if not (expert_gate_proj and expert_up_proj and expert_down_proj):
            print(f"    WARNING: No per-expert weights found for layer {layer_idx} MoE fusion!")
            continue

        # w13: batched nZ conversion for all experts
        # TP: row split gate/up along dim0 (moe_intermediate_size / tp)
        if len(expert_gate_proj) == num_experts and len(expert_up_proj) == num_experts:
            # Stack all 128 experts into [E, ewd/tp, H] tensors
            gate_stack = torch.stack([expert_gate_proj[eid][RANK_ID * ewd_per_rank : (RANK_ID + 1) * ewd_per_rank, :] for eid in range(num_experts)])
            up_stack = torch.stack([expert_up_proj[eid][RANK_ID * ewd_per_rank : (RANK_ID + 1) * ewd_per_rank, :] for eid in range(num_experts)])
            # Fuse gate+up → w13_kn: cat along K dim then transpose → [E, H, ewd/tp*2]
            w13_batch = torch.cat([gate_stack, up_stack], dim=1).transpose(-1, -2)
            w13_nz = rowmajor_to_nz_batched(w13_batch).npu()
            w13_name = f"model.layers.{layer_idx}.mlp.experts.w13_weight"
            device_weights[w13_name] = w13_nz.data_ptr()
            keep_alive[w13_name] = w13_nz
            total_bytes += w13_nz.numel() * w13_nz.element_size()
            print(f"    Layer {layer_idx}: Fused w13_weight (nZ batched): {num_experts} experts, addr=0x{w13_nz.data_ptr():x}")
            any_moe_fused = True
            del gate_stack, up_stack, w13_batch  # free CPU memory

        # w2: batched nZ conversion for all experts
        # TP: col split down along dim1 (moe_intermediate_size / tp)
        if len(expert_down_proj) == num_experts:
            # Stack all 128 experts into [E, H, ewd/tp] then transpose → [E, ewd/tp, H]
            down_stack = torch.stack([expert_down_proj[eid][:, RANK_ID * ewd_per_rank : (RANK_ID + 1) * ewd_per_rank] for eid in range(num_experts)])
            w2_batch = down_stack.transpose(-1, -2)  # [E, ewd/tp, H]
            w2_nz = rowmajor_to_nz_batched(w2_batch).npu()
            w2_name = f"model.layers.{layer_idx}.mlp.experts.w2_weight"
            device_weights[w2_name] = w2_nz.data_ptr()
            keep_alive[w2_name] = w2_nz
            total_bytes += w2_nz.numel() * w2_nz.element_size()
            print(f"    Layer {layer_idx}: Fused w2_weight (nZ batched): {num_experts} experts")
            any_moe_fused = True
            del down_stack, w2_batch  # free CPU memory

        # Free per-layer expert weights after processing
        del layer_expert_weights[layer_idx]

    if not any_moe_fused:
        print("    WARNING: No per-expert weights found for any layer's MoE fusion!")

    print(f"    Expert nZ conversion+upload: {time.time()-t3:.1f}s")
    print(f"    Total weight processing: {time.time()-t0:.1f}s ({len(device_weights)} tensors, {total_bytes/1024/1024:.1f} MB)")

    # Keep CPU weights for the independent full-model reference.

    # ── 5. Prepare KV cache ────────────────────────────────────────────────
    # Allocate one KV cache per decoder layer.
    num_layers_used = cfg["num_hidden_layers"]
    K_cache = []
    V_cache = []
    K_cache_tensors = []  # Keep tensors alive for verification
    V_cache_tensors = []
    for _ in range(num_layers_used):
        k = torch.zeros(NUM_BLOCKS, KV_BLOCK_SIZE,
                        cfg["num_key_value_heads"] // TP_SIZE, cfg["head_dim"],
                        dtype=torch.bfloat16).npu()
        v = torch.zeros(NUM_BLOCKS, KV_BLOCK_SIZE,
                        cfg["num_key_value_heads"] // TP_SIZE, cfg["head_dim"],
                        dtype=torch.bfloat16).npu()
        K_cache.append(k.data_ptr())
        V_cache.append(v.data_ptr())
        K_cache_tensors.append(k)
        V_cache_tensors.append(v)
    print(f"[5] KV cache: {num_layers_used} layers x {NUM_BLOCKS} blocks")

    # ── 6. Compute sin_cos cache ───────────────────────────────────────────
    sin_cos = _compute_cos_sin_cache(
        cfg["rope_theta"], cfg["max_position_embeddings"], cfg["head_dim"]
    ).to(torch.bfloat16).npu()
    print(f"[6] sin_cos cache: {sin_cos.shape}")

    # ── 7. Prepare input tensors ───────────────────────────────────────────
    num_tokens = BATCH_SIZE * SEQ_LEN
    input_ids = torch.arange(64, 64 + num_tokens, dtype=torch.int32).npu()
    positions = torch.zeros(num_tokens, dtype=torch.int64).npu()
    slot_mapping = (torch.arange(num_tokens, dtype=torch.int32) * KV_BLOCK_SIZE).npu()
    # FAI recomputes maxKvSeqlen from actual lengths on device before reading
    # the table, so its physical row stride follows the current KV length.
    table_width = (SEQ_LEN + KV_BLOCK_SIZE - 1) // KV_BLOCK_SIZE
    block_tables = torch.zeros(BATCH_SIZE, table_width, dtype=torch.int32)
    block_tables[:, 0] = torch.arange(BATCH_SIZE, dtype=torch.int32)
    block_tables = block_tables.npu()
    # FAI kernel reads kv_seq_len as int32_t, so use int32 (not int64)
    kv_seq_len = torch.full((BATCH_SIZE,), SEQ_LEN, dtype=torch.int32).npu()
    q_seq_len = torch.full((BATCH_SIZE,), SEQ_LEN, dtype=torch.int32).npu()
    # Attention mask: for causal attention with maskType=1 (MASK_SPEC)
    # Using a simple zero mask for now (all positions visible)
    mask = torch.zeros(1024, 1024, dtype=torch.bfloat16).npu()

    # Output buffers
    q_dim = (cfg["num_attention_heads"] // TP_SIZE) * cfg["head_dim"]
    # hidden_states receives the final pipeline output (lm_head: [num_tokens, vocab_size])
    hidden_states = torch.empty(num_tokens, cfg["vocab_size"], dtype=torch.bfloat16).npu()
    # Retain the last layer's debug outputs through the complete forward.
    fai_output = torch.empty(num_tokens, q_dim, dtype=torch.bfloat16).npu()
    # Gate projection output buffer [num_tokens, num_experts]
    gate_output = torch.empty(num_tokens, cfg["num_experts"], dtype=torch.bfloat16).npu()
    # Topk weights output buffer: kernel writes [num_tokens * topK] values
    topk_output = torch.empty(num_tokens, cfg["num_experts_per_tok"], dtype=torch.bfloat16).npu()
    topk_indices_output = torch.empty(num_tokens, cfg["num_experts_per_tok"], dtype=torch.int32).npu()
    final_norm_output = torch.empty(num_tokens, cfg["hidden_size"], dtype=torch.bfloat16).npu()

    print(f"[7] Input tensors ready  input_ids={input_ids.tolist()}")

    # ── 8. Forward ─────────────────────────────────────────────────────────
    modelArgs = {
        "batch_size": BATCH_SIZE,
        "topk": cfg["num_experts_per_tok"],
        "hidden_size": cfg["hidden_size"],
        "vocab_size": cfg["vocab_size"],
        "num_experts": cfg["num_experts"],
        "head_dim": cfg["head_dim"],
        "num_attention_heads": cfg["num_attention_heads"],
        "num_key_value_heads": cfg["num_key_value_heads"],
        "intermediate_size": cfg["intermediate_size"],
        "num_hidden_layers": cfg["num_hidden_layers"],
        "max_position_embeddings": cfg["max_position_embeddings"],
        "moe_intermediate_size": cfg["moe_intermediate_size"],
    }

    print("[8] Calling megaForward ...")
    dump_output = {
        "faiOutput": fai_output.data_ptr(),
        "gateOutputPtr": gate_output.data_ptr(),
        "topkOutputPtr": topk_output.data_ptr(),
        "lastTopkIndicesPtr": topk_indices_output.data_ptr(),
        "finalNormOutputPtr": final_norm_output.data_ptr(),
        "inputIdsPtr": input_ids.data_ptr(),
    }
    if BENCHMARK_ONLY:
        dump_output = {}  # Production graph: exclude debug copies/buffer retention.
    torch.npu.synchronize()
    torch.npu.empty_cache()  # Allow ACL graph buffers to use freed staging allocations.
    retired_inputs = []
    def forward_once(replay, synchronize=True):
        nonlocal input_ids
        if not BENCHMARK_ONLY and os.environ.get("REBIND_INPUT_IDS") == "1" and replay:
            old_input = input_ids
            input_ids = old_input.clone()
            old_input.zero_()  # A stale binding must produce a different result.
            retired_inputs.append(old_input)
            dump_output["inputIdsPtr"] = input_ids.data_ptr()
            torch.npu.synchronize()
        fwd_result = mega_pybind.forward(
            stream_address = acl_stream,
            modelArgs=modelArgs,
            aicpuDim=4,
            q_seq_lens=SEQ_LEN,
            layers_to_capture=[],
            aux_hidden_states=[],
            hidden_states_ptr=hidden_states.data_ptr(),
            input_ids_ptr=input_ids.data_ptr(),
            position_ptr=positions.data_ptr(),
            sin_cos_ptr=sin_cos.data_ptr(),
            weights=device_weights,
            k_cache=K_cache,
            v_cache=V_cache,
            block_tables=block_tables.data_ptr(),
            slot_mapping=slot_mapping.data_ptr(),
            kv_seq_len=kv_seq_len.data_ptr(),
            q_seq_len=q_seq_len.data_ptr(),
            mask=mask.data_ptr(),
            num_blocks=NUM_BLOCKS,
            mask_type=1,
            tp_size=TP_SIZE,
            rankId=RANK_ID,
            check_accuracy=False,
            dumpOutput=dump_output,
        )
        if not fwd_result or not fwd_result.get("output_dev_ptr"):
            raise RuntimeError("megaForward did not return a valid output")
        if synchronize:
            ret = acl.rt.synchronize_stream(acl_stream)
            if ret:
                raise RuntimeError(f"Forward stream failed: {ret}")
        if not BENCHMARK_ONLY:
            print(f"Forward replay {replay} completed", flush=True)
        return fwd_result
    if BENCHMARK_ONLY:
        from benchmark_forward import benchmark_forward
        benchmark_forward(forward_once, acl_stream,
                          dict(model_path=MODEL_PATH, random_weights=RANDOM_WEIGHTS,
                               device_id=DEVICE_ID, process_id=os.getpid(), tp_size=TP_SIZE, batch_size=BATCH_SIZE,
                               sequence_length=SEQ_LEN, num_layers=cfg["num_hidden_layers"],
                               scheduling_mode=scheduling_mode,
                               token_ids=input_ids.cpu().tolist(), position=0), acl,
                          tuning_status=mega_pybind.static_tuning_status)
        mega_pybind.finalize()
        return 0
    def read_cache(pointer):
        row_bytes = (cfg["num_key_value_heads"] // TP_SIZE) * cfg["head_dim"] * 2
        return b"".join(mega_pybind.d2h(pointer + i * KV_BLOCK_SIZE * row_bytes, row_bytes)
                        for i in range(BATCH_SIZE))
    def replay_snapshot(result):
        snapshot = {}
        for name in ("output", "fai", "gate", "topk"):
            snapshot[name] = mega_pybind.d2h(result[f"{name}_dev_ptr"], result[f"{name}_bytes"])
        snapshot["k_cache"] = read_cache(K_cache[-1])
        snapshot["v_cache"] = read_cache(V_cache[-1])
        snapshot["topk_indices"] = mega_pybind.d2h(topk_indices_output.data_ptr(), BATCH_SIZE * cfg["num_experts_per_tok"] * 4)
        snapshot["final_norm"] = mega_pybind.d2h(final_norm_output.data_ptr(), BATCH_SIZE * cfg["hidden_size"] * 2)
        return snapshot
    replay_errors = []
    def check_replay(first, current, mode, replay):
        changed = [name for name in first if first[name] != current[name]]
        if changed:
            replay_errors.append(f"{mode} replay {replay}: {changed}")
            for name in changed:
                dtype = torch.int32 if name == "topk_indices" else torch.bfloat16
                initial = torch.frombuffer(bytearray(first[name]), dtype=dtype).float()
                latest = torch.frombuffer(bytearray(current[name]), dtype=dtype).float()
                print(f"[REPLAY MISMATCH] {mode} {replay} {name}: "
                      f"max_abs_diff={(initial - latest).abs().max().item():.6g}", flush=True)
    first_replay = None
    for replay in range(int(os.environ.get("REPLAYS", "5"))):
        fwd_result = forward_once(replay)
        snapshot = replay_snapshot(fwd_result)
        if first_replay is None:
            first_replay = snapshot
        else:
            check_replay(first_replay, snapshot, scheduling_mode, replay)
    print("    megaForward OK")
    print(f"    fwd_result keys: {list(fwd_result.keys()) if fwd_result else 'empty'}")
    if fwd_result:
        print(f"    output_dev_ptr=0x{fwd_result.get('output_dev_ptr', 0):x} output_bytes={fwd_result.get('output_bytes', 0)}")
        print(f"    fai_dev_ptr=0x{fwd_result.get('fai_dev_ptr', 0):x} fai_bytes={fwd_result.get('fai_bytes', 0)}")
        print(f"    gate_dev_ptr=0x{fwd_result.get('gate_dev_ptr', 0):x} gate_bytes={fwd_result.get('gate_bytes', 0)}")
        print(f"    topk_dev_ptr=0x{fwd_result.get('topk_dev_ptr', 0):x} topk_bytes={fwd_result.get('topk_bytes', 0)}")

    # Compare retained debug outputs and final logits with independent eager ops.
    from reference_forward import forward_reference
    reference_device = os.environ.get("REFERENCE_DEVICE", "cpu")
    if reference_device not in ("cpu", "npu"):
        raise ValueError("REFERENCE_DEVICE must be cpu or npu")
    print(f"[REFERENCE] device={reference_device}", flush=True)
    reference = forward_reference(weights, cfg, device=reference_device, token_ids=input_ids.cpu().tolist())
    torch.npu.synchronize()
    torch.npu.empty_cache()
    q_begin = RANK_ID * q_heads_per_rank
    kv_begin = RANK_ID * kv_heads_per_rank
    reference["fai"] = reference["fai"][:, q_begin:q_begin + q_heads_per_rank]
    for name in ("k_cache", "v_cache"):
        reference[name] = reference[name][:, kv_begin:kv_begin + kv_heads_per_rank]
    def read_output(name, pointer, shape):
        count = 1
        for dim in shape:
            count *= dim
        data = read_cache(pointer) if name in ("k_cache", "v_cache") else mega_pybind.d2h(pointer, count * 2)
        if len(data) != count * 2:
            raise RuntimeError(f"{name}: D2H failed or returned incomplete data")
        output = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).float().reshape(shape)
        if not torch.isfinite(output).all():
            raise AssertionError(f"{name}: output contains NaN/Inf")
        return output
    checks = [
        ("final_norm", final_norm_output.data_ptr(), reference["final_norm"].shape),
        ("fai", fwd_result["fai_dev_ptr"], reference["fai"].shape),
        ("gate", fwd_result["gate_dev_ptr"], reference["gate"].shape),
        ("topk", fwd_result["topk_dev_ptr"], reference["topk"].shape),
        ("logits", fwd_result["output_dev_ptr"], reference["logits"].shape),
        ("k_cache", K_cache[-1], reference["k_cache"].shape),
        ("v_cache", V_cache[-1], reference["v_cache"].shape),
    ]
    actuals = {name: read_output(name, pointer, shape) for name, pointer, shape in checks}
    actual_indices = torch.frombuffer(bytearray(mega_pybind.d2h(topk_indices_output.data_ptr(),
                                                              BATCH_SIZE * cfg["num_experts_per_tok"] * 4)), dtype=torch.int32)
    print(f"[EXPERTS] actual={actual_indices.tolist()} reference={reference['topk_indices'].flatten().tolist()}", flush=True)
    # Isolate LM-head arithmetic from upstream errors using its actual input.
    if reference_device == "cpu":
        same_input_logits = (actuals["final_norm"] @ weights["lm_head.weight"].float().t()).to(torch.bfloat16).float()
    else:
        same_input_logits = torch.nn.functional.linear(actuals["final_norm"].to(device="npu", dtype=torch.bfloat16),
                                                       weights["lm_head.weight"].to("npu")).float().cpu()
    torch.npu.empty_cache()
    print(f"[LM HEAD SAME INPUT] max_abs_diff={(actuals['logits'] - same_input_logits).abs().max().item():.6g}", flush=True)
    errors = replay_errors
    for name, actual in actuals.items():
        expected = reference[name]
        diff = (actual - expected).abs().max().item()
        nrmse = torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected).clamp_min(1e-8)
        cosine = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
        print(f"[VERIFY] {name}: max_abs_diff={diff:.6g} nrmse={nrmse.item():.6g} cosine={cosine.item():.8f}")
        if name == "logits":
            print(f"[LOGITS] actual_top1={actual.argmax(-1).tolist()} "
                  f"reference_top1={expected.argmax(-1).tolist()}")
        try:
            torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)
            print(f"PASS: {name}")
        except AssertionError:
            mismatch = (actual - expected).abs() > (0.03 + 0.03 * expected.abs())
            indices = mismatch.flatten().nonzero().flatten()[:5]
            print(f"FAIL: {name}: {mismatch.sum().item()}/{actual.numel()} elements; "
                  f"sample_actual={actual.flatten()[indices].tolist()} "
                  f"sample_reference={expected.flatten()[indices].tolist()}")
            errors.append(f"{reference_device} reference {name}")
    if errors:
        raise AssertionError("Numerical checks failed: " + ", ".join(errors))

    # ── 10. Finalize ───────────────────────────────────────────────────────
    mega_pybind.finalize()
    print("[10] megaFinalize OK")
    print("=" * 60)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

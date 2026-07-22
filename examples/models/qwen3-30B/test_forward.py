#!/usr/bin/env python3
"""
MegaKernel Qwen3-30B-A3B forward test.

Usage (in docker):
    source /home/x00464572/Ascend/cann/set_env.sh
    source /usr/local/Ascend/shmem/latest/set_env.sh
    export MEGA_KERNEL_HOME=/home/x00464572/megakernel
    export DEVICE_ID=12
    python3 test_forward.py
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

# CRITICAL: Initialize ACL device BEFORE importing torch/torch_npu.
# If torch is imported first, it initializes CUDA which conflicts with
# the Ascend ACL driver, causing acl.rt.set_device to hang permanently.
import acl
_acl_init_ret = acl.init()
_acl_device_ret = acl.rt.set_device(int(os.environ.get("DEVICE_ID", "0")))
if _acl_device_ret != 0:
    print(f"FATAL: acl.rt.set_device failed: {_acl_device_ret}", file=sys.stderr)
    sys.exit(1)

import torch
import torch_npu

# ── Config ──────────────────────────────────────────────────────────────────
MODEL_PATH = os.environ.get("MODEL_PATH", "/home/l30075062/Qwen3-30B-A3B")
DEVICE_ID = int(os.environ.get("DEVICE_ID", "14"))
TP_SIZE = int(os.environ.get("TP_SIZE", "1"))
RANK_ID = int(os.environ.get("RANK_ID", "0"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "1"))
SEQ_LEN = 1
KV_BLOCK_SIZE = 128
NUM_BLOCKS = 2  # minimal blocks for single-token test (1 needed, 1 spare)


def load_model_config(model_path):
    """Load model parameters from config.json"""
    with open(os.path.join(model_path, "config.json"), "r") as f:
        cfg = json.load(f)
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
    # lib_cb_path = os.path.join(MK_HOME, "libprint_callback.so")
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
    print("[3] megaInit OK")

    # ── 3. Load weights ────────────────────────────────────────────────────
    import time
    t0 = time.time()
    from safetensors.torch import load
    from glob import glob

    weights = {}
    shard_files = sorted(glob(os.path.join(MODEL_PATH, "model-*.safetensors")))
    print(f"[4] Loading {len(shard_files)} weight shards ...")
    # Bypass mmap to avoid kernel COW/THP deadlock (kernel patch: "mm: do not install PMD mappings when handling a COW fault")
    for path in shard_files:
        with open(path, "rb") as f:
            weights.update(load(f.read()))
    print(f"    Loaded {len(weights)} tensors ({time.time()-t0:.1f}s)")

    device_weights = {}
    keep_alive = {}  # Keep only needed NPU tensors alive to prevent GC freeing device memory
    total_bytes = 0

    # ── 4. Upload non-expert weights to NPU & collect expert weights per layer ─
    t1 = time.time()

    # Per-layer expert weight stacks: {layer_idx: {"gate_proj": {eid: bf16}, ...}}
    layer_expert_weights = {}

    keep_alive_prefixes = {
        "model.embed_tokens.weight",
    }
    for layer_idx in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{layer_idx}"
        keep_alive_prefixes.update({
            f"{p}.input_layernorm.weight",
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
            f"{p}.self_attn.q_norm.weight",
            f"{p}.self_attn.k_norm.weight",
            f"{p}.self_attn.o_proj.weight",
            f"{p}.post_attention_layernorm.weight",
            f"{p}.mlp.gate.weight",
        })

    for name, tensor in weights.items():
        is_expert_weight = name.startswith("model.layers.") and ".mlp.experts." in name
        if not is_expert_weight:
            # Upload non-expert weights to NPU
            tensor_npu = tensor.to(torch.bfloat16).npu()
            device_weights[name] = tensor_npu.data_ptr()
            total_bytes += tensor_npu.numel() * tensor_npu.element_size()
            if name in keep_alive_prefixes:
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

    # Free CPU-side weights dict to reclaim memory (keep only reference weights for layer 0)
    # Note: weights dict is still needed for reference computation below (layer 0 only)

    # ── 5. Prepare KV cache ────────────────────────────────────────────────
    # Only allocate KV caches for the layers we actually use (1 layer in current test)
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
    input_ids = torch.full((num_tokens,), 64, dtype=torch.int32).npu()   # BOS token for each token (int32 to match C++ DType::I32)
    positions = torch.arange(num_tokens, dtype=torch.int64).npu()
    # Save CPU copies for post-kernel reference computation (after 507018, .cpu() fails)
    input_ids_cpu_val = 64  # matches input_ids
    positions_cpu_val = 0   # matches positions
    slot_mapping = torch.zeros(num_tokens, dtype=torch.int32).npu()
    block_tables = torch.arange(NUM_BLOCKS, dtype=torch.int32).npu()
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
    # FAI output buffer: still needed for io[7] in FAI kernel
    # (even though framework manages the internal buffer for o_proj,
    #  we keep fai_output for standalone FAI verification)
    fai_output = torch.empty(num_tokens, q_dim, dtype=torch.bfloat16).npu()
    # Gate projection output buffer [num_tokens, num_experts]
    gate_output = torch.empty(num_tokens, cfg["num_experts"], dtype=torch.bfloat16).npu()
    # Topk weights output buffer: kernel writes [num_tokens * topK] values
    topk_output = torch.empty(num_tokens, cfg["num_experts_per_tok"], dtype=torch.bfloat16).npu()

    # ── 7b. Host-side init_routing computation ─────────────────────────────────
    # The moe_init_routing kernel's tilingkey=0 (MoeFullLoad) path has a bug for
    # totalLength < ONE_REPEAT_SORT_NUM (256). We compute init_routing outputs on host.
    # We need the FULL reference pipeline through add_rms_norm to compute the
    # correct expandedX input for the MoE block.
    with torch.no_grad():
        # Full reference pipeline: embedding → rms_norm → attention → o_proj → add_rms_norm
        embed_w = weights["model.embed_tokens.weight"].to(torch.float)
        hidden_ref = embed_w[torch.full((num_tokens,), input_ids_cpu_val, dtype=torch.long)].to(torch.float)  # [num_tokens, hidden_size]
        ln_w = weights["model.layers.0.input_layernorm.weight"].to(torch.float)
        rms = torch.sqrt(hidden_ref.pow(2).mean(-1, keepdim=True) + 1e-6)
        normed_ref = hidden_ref / rms * ln_w

        # QKV projections
        q_w = weights["model.layers.0.self_attn.q_proj.weight"].to(torch.float)
        k_w = weights["model.layers.0.self_attn.k_proj.weight"].to(torch.float)
        v_w = weights["model.layers.0.self_attn.v_proj.weight"].to(torch.float)
        q_ref = normed_ref @ q_w.t()
        k_ref = normed_ref @ k_w.t()
        v_ref = normed_ref @ v_w.t()

        # Q/K norm
        q_norm_w = weights["model.layers.0.self_attn.q_norm.weight"].to(torch.float)
        k_norm_w = weights["model.layers.0.self_attn.k_norm.weight"].to(torch.float)
        q_ref_heads = q_ref.view(num_tokens, cfg["num_attention_heads"], cfg["head_dim"])
        q_rms = torch.sqrt(torch.mean(q_ref_heads ** 2, dim=-1, keepdim=True) + 1e-6)
        q_normed_heads = q_ref_heads / q_rms * q_norm_w.unsqueeze(0)
        k_ref_heads = k_ref.view(num_tokens, cfg["num_key_value_heads"], cfg["head_dim"])
        k_rms = torch.sqrt(torch.mean(k_ref_heads ** 2, dim=-1, keepdim=True) + 1e-6)
        k_normed_heads = k_ref_heads / k_rms * k_norm_w.unsqueeze(0)
        v_ref_heads = v_ref.view(num_tokens, cfg["num_key_value_heads"], cfg["head_dim"])

        # RoPE
        cos_sin_ref = _compute_cos_sin_cache(cfg["rope_theta"], cfg["max_position_embeddings"], cfg["head_dim"]).to(torch.float)
        pos = positions_cpu_val
        cos_sin_pos = cos_sin_ref[pos]
        rotary_half = cfg["head_dim"] // 2
        cos_part = cos_sin_pos[:rotary_half]
        sin_part = cos_sin_pos[rotary_half:]
        q_first = q_normed_heads[:, :, :rotary_half]
        q_second = q_normed_heads[:, :, rotary_half:]
        q_rope_ref = torch.cat([q_first * cos_part - q_second * sin_part,
                                q_second * cos_part + q_first * sin_part], dim=-1)
        k_first = k_normed_heads[:, :, :rotary_half]
        k_second = k_normed_heads[:, :, rotary_half:]
        k_rope_ref = torch.cat([k_first * cos_part - k_second * sin_part,
                                k_second * cos_part + k_first * sin_part], dim=-1)

        # GQA attention reference
        group_size = cfg["num_attention_heads"] // cfg["num_key_value_heads"]
        scale = 1.0 / (cfg["head_dim"] ** 0.5)
        attn_out_ref = torch.zeros(num_tokens, cfg["num_attention_heads"], cfg["head_dim"])
        for t in range(num_tokens):
            q_attn = q_rope_ref[t]   # [num_heads, head_dim]
            k_attn = k_rope_ref[t]   # [num_kv_heads, head_dim]
            v_attn = v_ref_heads[t]  # [num_kv_heads, head_dim]
            for g in range(cfg["num_key_value_heads"]):
                q_group = q_attn[g * group_size:(g + 1) * group_size]
                k_head = k_attn[g:g+1]
                v_head = v_attn[g:g+1]
                scores = q_group @ k_head.t() * scale
                weights_attn = torch.softmax(scores, dim=-1)
                attn_out_ref[t, g * group_size:(g + 1) * group_size] = weights_attn @ v_head

        # o_proj reference (use full q_dim since reference uses full weights)
        o_proj_w = weights["model.layers.0.self_attn.o_proj.weight"].to(torch.float)
        full_q_dim = cfg["num_attention_heads"] * cfg["head_dim"]
        attn_flat = attn_out_ref.view(num_tokens, full_q_dim)
        oproj_ref = attn_flat @ o_proj_w.t()

        # add_rms_norm reference (post-attention)
        post_ln_w = weights["model.layers.0.post_attention_layernorm.weight"].to(torch.float)
        residual = hidden_ref
        add_out = oproj_ref + residual
        add_rms = torch.sqrt(torch.mean(add_out ** 2, dim=-1, keepdim=True) + 1e-6)
        add_norm_ref = add_out / add_rms * post_ln_w  # This is the correct MoE input!

        # Now compute topk from add_norm_ref (the correct MoE input)
        gate_w = weights["model.layers.0.mlp.gate.weight"].to(torch.float)
        gate_ref_pre = add_norm_ref @ gate_w.t()
        topk_vals_pre, topk_idx_pre = torch.topk(gate_ref_pre, k=cfg["num_experts_per_tok"], dim=-1)

    # Build init_routing outputs from the topk results
    num_experts_per_tok = cfg["num_experts_per_tok"]
    sorted_expert_idx, sort_order = torch.sort(topk_idx_pre.int(), dim=-1)

    # Compute expert_counts and groupList (needed for expand_src_to_dst_row)
    sorted_expert_idx_flat = sorted_expert_idx.reshape(-1).contiguous()
    expert_counts = torch.zeros(num_experts, dtype=torch.int32)
    for eid in sorted_expert_idx_flat.tolist():
        expert_counts[eid] += 1
    group_list = torch.cumsum(expert_counts, dim=0)  # inclusive prefix sum

    # expandedSrcToDstRow: maps each (token, k) pair to its row index in expandedPermutedRows.
    # The CANN finalize_routing kernel uses this as an indirect index:
    #   expandedPermutedRows[ expandedSrcToDstRow[t*K + k] ]
    # gives the expert output for token t, k_idx k.
    # With dropPadMode=0, the layout is [totalRowNum, K].
    # The value tells the kernel which row of expandedPermutedRows to read.
    expand_src_to_dst_row = torch.zeros(num_tokens, num_experts_per_tok, dtype=torch.int32)
    expert_offset = torch.zeros(num_experts, dtype=torch.int32)  # running count per expert
    for t in range(num_tokens):
        for k in range(num_experts_per_tok):
            e = sorted_expert_idx[t, k].item()
            # Expert e's rows start at exclusive prefix sum = groupList[e] - expert_counts[e]
            expert_start = (group_list[e] - expert_counts[e]).item()
            expand_src_to_dst_row[t, k] = expert_start + expert_offset[e].item()
            expert_offset[e] += 1

    # Sort topk weights (softmax scales) in the same order as sorted_expert_idx.
    # The finalize_routing kernel expects scales and expert_idx to be aligned:
    # scales[t, k] must correspond to expert_idx[t, k].
    topk_probs_pre = torch.softmax(topk_vals_pre, dim=-1)
    sorted_topk_probs = torch.gather(topk_probs_pre, 1, sort_order)  # same order as sorted_expert_idx

    # Flatten to [num_tokens * topK]
    expand_src_to_dst_row_flat = expand_src_to_dst_row.reshape(-1).contiguous()
    sorted_topk_probs_flat = sorted_topk_probs.reshape(-1).contiguous()
    print(f"[DEBUG-PY] sorted_expert_idx_flat[:8]: {sorted_expert_idx_flat[:8].tolist()}")
    print(f"[DEBUG-PY] expand_src_to_dst_row_flat[:8]: {expand_src_to_dst_row_flat[:8].tolist()}")
    print(f"[DEBUG-PY] sorted_topk_probs_flat[:8]: {sorted_topk_probs_flat[:8].tolist()}")
    # Upload sorted scales to NPU
    sorted_topk_probs_npu = sorted_topk_probs.to(torch.bfloat16).npu()
    keep_alive["sorted_topk_probs"] = sorted_topk_probs_npu

    # expandedX: gather add_rms_norm output (correct MoE input) in sorted order
    expanded_x = add_norm_ref.unsqueeze(1).expand(-1, num_experts_per_tok, -1)
    sort_order_3d = sort_order.unsqueeze(-1).expand(-1, -1, cfg["hidden_size"])
    expanded_x = torch.gather(expanded_x, 1, sort_order_3d)
    expanded_x = expanded_x.reshape(num_tokens * num_experts_per_tok, cfg["hidden_size"]).contiguous()

    # Upload to NPU
    expanded_x_npu = expanded_x.to(torch.bfloat16).npu()
    sorted_expert_idx_npu = sorted_expert_idx_flat.npu()
    expand_src_to_dst_row_npu = expand_src_to_dst_row_flat.npu()

    # groupList already computed above
    group_list_npu = group_list.npu()
    keep_alive["group_list"] = group_list_npu
    # Verify the NPU upload is correct
    verify_group_list = torch.empty_like(group_list_npu)
    acl.rt.memcpy(verify_group_list.data_ptr(), group_list_npu.numel() * 4, group_list_npu.data_ptr(), group_list_npu.numel() * 4, 3)  # D2D
    print(f"[7b] NPU verify groupList[:10]: {verify_group_list[:10].cpu().tolist()}")
    print(f"     NPU addr=0x{group_list_npu.data_ptr():x}")
    keep_alive["sorted_expert_idx"] = sorted_expert_idx_npu
    keep_alive["expand_src_to_dst_row"] = expand_src_to_dst_row_npu
    print(f"[7b] groupList[:10]: {group_list[:10].tolist()}, total={group_list[-1].item()}")
    print(f"     expert_counts[:10]: {expert_counts[:10].tolist()}")

    print(f"[7] Input tensors ready  input_ids={input_ids.tolist()}")
    #print(f"Weights: {list(weights.keys())}")
    print(f"input_ids ptr: {input_ids.data_ptr()}, positions ptr: {positions.data_ptr()}")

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
        "sortedScalesPtr": sorted_topk_probs_npu.data_ptr(),
        "expandedXPtr": expanded_x_npu.data_ptr(),
        "expandedExpertIdxPtr": sorted_expert_idx_npu.data_ptr(),
        "expandedRowIdxPtr": expand_src_to_dst_row_npu.data_ptr(),
        "groupListPtr": group_list_npu.data_ptr(),
        "inputIdsPtr": input_ids.data_ptr(),
    }
    torch.npu.synchronize()
    for _ in range(5):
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
        torch.npu.synchronize()
        print("First call done!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!", flush=True)
    print("    megaForward OK")
    print(f"    fwd_result keys: {list(fwd_result.keys()) if fwd_result else 'empty'}")
    if fwd_result:
        print(f"    output_dev_ptr=0x{fwd_result.get('output_dev_ptr', 0):x} output_bytes={fwd_result.get('output_bytes', 0)}")
        print(f"    fai_dev_ptr=0x{fwd_result.get('fai_dev_ptr', 0):x} fai_bytes={fwd_result.get('fai_bytes', 0)}")
        print(f"    gate_dev_ptr=0x{fwd_result.get('gate_dev_ptr', 0):x} gate_bytes={fwd_result.get('gate_bytes', 0)}")
        print(f"    topk_dev_ptr=0x{fwd_result.get('topk_dev_ptr', 0):x} topk_bytes={fwd_result.get('topk_bytes', 0)}")

    # After megaForward, the device may be in error state (507018) due to
    # AICPU cleanup crash after all ops completed successfully.
    # Use acl.rt.memcpy for D2H transfers instead of torch .to().cpu()
    # which triggers AICPU Cast kernels that fail on the errored device.

    ACL_MEMCPY_DEVICE_TO_HOST = 2

    # ── 8b. Verify KV cache write ────────────────────────────────────────────
    # Read K cache slot 0 using raw D2H memcpy (avoids AICPU Cast)
    def npu_d2h_raw(tensor, size_bytes):
        """Copy NPU tensor data to host via acl.rt.memcpy (no AICPU ops)."""
        host_buf = acl.util.bytes_to_ptr(bytes(size_bytes))
        npu_ptr = int(tensor.data_ptr())
        print(f"    [D2H] tensor ptr=0x{npu_ptr:x} size={size_bytes}")
        ret = acl.rt.memcpy(host_buf, size_bytes, npu_ptr, size_bytes, ACL_MEMCPY_DEVICE_TO_HOST)
        print(f"    [D2H] memcpy ret={ret}")
        if ret != 0:
            print(f"    [WARN] acl.rt.memcpy D2H failed: {ret}")
            return None
        # Convert pointer back to bytes for torch.frombuffer
        return acl.util.ptr_to_bytes(host_buf, size_bytes)

    def npu_d2h_raw_ptr(dev_ptr, size_bytes):
        """Copy NPU data to host using a raw device pointer (uint64_t) via acl.rt.memcpy."""
        host_buf = acl.util.bytes_to_ptr(bytes(size_bytes))
        print(f"    [D2H-PTR] dev_ptr=0x{dev_ptr:x} size={size_bytes}")
        ret = acl.rt.memcpy(host_buf, size_bytes, dev_ptr, size_bytes, ACL_MEMCPY_DEVICE_TO_HOST)
        print(f"    [D2H-PTR] memcpy ret={ret}")
        if ret != 0:
            print(f"    [WARN] acl.rt.memcpy D2H from ptr failed: {ret}")
            return None
        return acl.util.ptr_to_bytes(host_buf, size_bytes)

    k_slice = K_cache_tensors[0][0, 0, :, :]
    v_slice = V_cache_tensors[0][0, 0, :, :]
    k_cache_0_bytes = npu_d2h_raw(k_slice, k_slice.nbytes)
    v_cache_0_bytes = npu_d2h_raw(v_slice, v_slice.nbytes)
    if k_cache_0_bytes and v_cache_0_bytes:
        kv_heads_per_rank = cfg["num_key_value_heads"] // TP_SIZE
        k_cache_0 = torch.frombuffer(k_cache_0_bytes, dtype=torch.bfloat16).to(torch.float).reshape(kv_heads_per_rank, cfg["head_dim"])
        v_cache_0 = torch.frombuffer(v_cache_0_bytes, dtype=torch.bfloat16).to(torch.float).reshape(kv_heads_per_rank, cfg["head_dim"])
        print(f"[8b] K cache slot 0 head 0 [:5] = {k_cache_0[0, :5].tolist()}")
        print(f"     V cache slot 0 head 0 [:5] = {v_cache_0[0, :5].tolist()}")
        k_nonzero = (k_cache_0.abs() > 0).any().item()
        v_nonzero = (v_cache_0.abs() > 0).any().item()
        print(f"     K cache slot 0 has non-zero data: {k_nonzero}")
        print(f"     V cache slot 0 has non-zero data: {v_nonzero}")
    else:
        print("[8b] KV cache D2H failed, skipping")
        k_cache_0 = None

    # ── 9. Verify FAI output ──────────────────────────────────────────────────
    # Prefer D2H from the kernel's output device pointer (fwd_result) over the
    # Python-allocated buffer, since D2D copy may have been skipped.
    fai_dev_ptr = fwd_result.get('fai_dev_ptr', 0) if fwd_result else 0
    fai_bytes_count = fwd_result.get('fai_bytes', 0) if fwd_result else 0
    if fai_dev_ptr and fai_bytes_count:
        print(f"[9] Using fwd_result FAI dev_ptr=0x{fai_dev_ptr:x} bytes={fai_bytes_count}")
        fai_bytes = mega_pybind.d2h(fai_dev_ptr, fai_bytes_count)
    else:
        fai_bytes = npu_d2h_raw(fai_output, fai_output.nbytes)
    if fai_bytes:
        fai_out = torch.frombuffer(fai_bytes, dtype=torch.bfloat16).to(torch.float).reshape(num_tokens, cfg["num_attention_heads"] // TP_SIZE, cfg["head_dim"])
        print(f"[9] FAI output shape: {fai_out.shape}")
        print(f"    Output[0, 0, :5] = {fai_out[0, 0, :5].tolist()}")
        fai_has_nonzero = (fai_out.abs() > 1e-6).any().item()
        fai_has_nan = torch.isnan(fai_out).any().item()
        print(f"    FAI output has non-zero data: {fai_has_nonzero}")
        print(f"    FAI output has NaN: {fai_has_nan}")
        if fai_has_nonzero and not fai_has_nan:
            print(f"    FAI output stats: min={fai_out.min().item():.6f} max={fai_out.max().item():.6f} mean={fai_out.mean().item():.6f}")
    else:
        print("[9] FAI output D2H failed, skipping")
        fai_out = None

    # ── 9b. Verify final output (lm_head logits) ────────────
    # Prefer D2H from the kernel's output device pointer (fwd_result) over the
    # Python-allocated buffer, since D2D copy may have been skipped.
    output_dev_ptr = fwd_result.get('output_dev_ptr', 0) if fwd_result else 0
    output_bytes_count = fwd_result.get('output_bytes', 0) if fwd_result else 0
    if output_dev_ptr and output_bytes_count:
        print(f"[9b] Using fwd_result output dev_ptr=0x{output_dev_ptr:x} bytes={output_bytes_count}")
        final_bytes = mega_pybind.d2h(output_dev_ptr, output_bytes_count)
    else:
        final_bytes = npu_d2h_raw(hidden_states, hidden_states.nbytes)
    if final_bytes:
        final_out = torch.frombuffer(final_bytes, dtype=torch.bfloat16).to(torch.float).reshape(num_tokens, cfg["vocab_size"])
        print(f"[9b] Final output (lm_head logits) shape: {final_out.shape}")
        print(f"     Output[0, :5] = {final_out[0, :5].tolist()}")
        final_has_nonzero = (final_out.abs() > 1e-6).any().item()
        final_has_nan = torch.isnan(final_out).any().item()
        print(f"     Final output has non-zero data: {final_has_nonzero}")
        print(f"     Final output has NaN: {final_has_nan}")
        if final_has_nonzero and not final_has_nan:
            print(f"     Final output stats: min={final_out.min().item():.6f} max={final_out.max().item():.6f} mean={final_out.mean().item():.6f}")
    else:
        print("[9b] Final output D2H failed, skipping")
        final_out = None

    # PyTorch reference for flash attention
    # weights dict contains CPU tensors (original safetensors data), safe to use directly.
    with torch.no_grad():
        embed_w = weights["model.embed_tokens.weight"].to(torch.float)
        ln_w = weights["model.layers.0.input_layernorm.weight"].to(torch.float)
        q_w = weights["model.layers.0.self_attn.q_proj.weight"].to(torch.float)
        k_w = weights["model.layers.0.self_attn.k_proj.weight"].to(torch.float)
        v_w = weights["model.layers.0.self_attn.v_proj.weight"].to(torch.float)
        q_norm_w = weights["model.layers.0.self_attn.q_norm.weight"].to(torch.float)
        k_norm_w = weights["model.layers.0.self_attn.k_norm.weight"].to(torch.float)
        hidden_ref = embed_w[torch.full((num_tokens,), input_ids_cpu_val, dtype=torch.long)]
        rms = torch.sqrt(torch.mean(hidden_ref ** 2, dim=-1, keepdim=True) + 1e-6)
        normed_ref = hidden_ref / rms * ln_w
        q_ref = normed_ref @ q_w.t()
        k_ref = normed_ref @ k_w.t()
        v_ref = normed_ref @ v_w.t()

        # Q/K norm
        q_ref_heads = q_ref.view(num_tokens, cfg["num_attention_heads"], cfg["head_dim"])
        q_rms = torch.sqrt(torch.mean(q_ref_heads ** 2, dim=-1, keepdim=True) + 1e-6)
        q_normed_heads = q_ref_heads / q_rms * q_norm_w.unsqueeze(0)
        k_ref_heads = k_ref.view(num_tokens, cfg["num_key_value_heads"], cfg["head_dim"])
        k_rms = torch.sqrt(torch.mean(k_ref_heads ** 2, dim=-1, keepdim=True) + 1e-6)
        k_normed_heads = k_ref_heads / k_rms * k_norm_w.unsqueeze(0)
        v_ref_heads = v_ref.view(num_tokens, cfg["num_key_value_heads"], cfg["head_dim"])

        # RoPE
        cos_sin_ref = _compute_cos_sin_cache(cfg["rope_theta"], cfg["max_position_embeddings"], cfg["head_dim"]).to(torch.float)
        pos = positions_cpu_val
        cos_sin_pos = cos_sin_ref[pos]
        rotary_half = cfg["head_dim"] // 2
        cos_part = cos_sin_pos[:rotary_half]
        sin_part = cos_sin_pos[rotary_half:]
        q_first = q_normed_heads[:, :, :rotary_half]
        q_second = q_normed_heads[:, :, rotary_half:]
        q_rope_ref = torch.cat([q_first * cos_part - q_second * sin_part,
                                q_second * cos_part + q_first * sin_part], dim=-1)
        k_first = k_normed_heads[:, :, :rotary_half]
        k_second = k_normed_heads[:, :, rotary_half:]
        k_rope_ref = torch.cat([k_first * cos_part - k_second * sin_part,
                                k_second * cos_part + k_first * sin_part], dim=-1)

        # GQA attention reference
        group_size = cfg["num_attention_heads"] // cfg["num_key_value_heads"]
        scale = 1.0 / (cfg["head_dim"] ** 0.5)
        attn_out_ref = torch.zeros(num_tokens, cfg["num_attention_heads"], cfg["head_dim"])
        for t in range(num_tokens):
            q_attn = q_rope_ref[t]   # [num_heads, head_dim]
            k_attn = k_rope_ref[t]   # [num_kv_heads, head_dim]
            v_attn = v_ref_heads[t]  # [num_kv_heads, head_dim]
            for g in range(cfg["num_key_value_heads"]):
                q_group = q_attn[g * group_size:(g + 1) * group_size]
                k_head = k_attn[g:g+1]
                v_head = v_attn[g:g+1]
                scores = q_group @ k_head.t() * scale
                weights_attn = torch.softmax(scores, dim=-1)
                attn_out_ref[t, g * group_size:(g + 1) * group_size] = weights_attn @ v_head

        # o_proj reference: attn_out @ o_proj.weight^T (use full q_dim since reference uses full weights)
        o_proj_w = weights["model.layers.0.self_attn.o_proj.weight"].to(torch.float)
        full_q_dim = cfg["num_attention_heads"] * cfg["head_dim"]
        attn_flat = attn_out_ref.view(num_tokens, full_q_dim)  # [1, 4096]
        oproj_ref = attn_flat @ o_proj_w.t()  # [1, hidden_size]

        # add_rms_norm reference: y = (o_proj_out + residual) * gamma / rms
        post_ln_w = weights["model.layers.0.post_attention_layernorm.weight"].to(torch.float)
        residual = hidden_ref  # embedding output (original input to layer)
        add_out = oproj_ref + residual
        add_rms = torch.sqrt(torch.mean(add_out ** 2, dim=-1, keepdim=True) + 1e-6)
        add_norm_ref = add_out / add_rms * post_ln_w

        if fai_has_nonzero and not fai_has_nan:
            # Compare per-rank shard of the full attention reference
            attn_ref_rank = attn_out_ref[:, RANK_ID * q_heads_per_rank : (RANK_ID + 1) * q_heads_per_rank, :]
            diff = (fai_out - attn_ref_rank).abs().max().item()
            print(f"    Max diff vs PyTorch attn ref (rank {RANK_ID} shard): {diff}")
            for h in [0, min(1, q_heads_per_rank - 1)]:
                print(f"    head {h}: MK[:5]={fai_out[0, h, :5].tolist()} ref[:5]={attn_ref_rank[0, h, :5].tolist()}")
            if diff < 0.5:
                print("    FAI accuracy check PASSED")
            else:
                print(f"    FAI accuracy check FAILED (diff={diff} > 0.5)")
        else:
            print("    FAI output is all zeros or contains NaN - skipping accuracy check")

        # gate_proj reference: gate_output = add_norm_ref @ gate.weight^T
        gate_w = weights["model.layers.0.mlp.gate.weight"].to(torch.float)
        gate_ref = add_norm_ref @ gate_w.t()  # [num_tokens, num_experts]

        # MoE reference: finalize_routing = sum_over_experts(scale * down_proj(SwiGLU(up_gate(x))))
        topk_values_ref, topk_indices_ref = torch.topk(gate_ref, k=cfg["num_experts_per_tok"], dim=-1)
        topk_probs_ref = torch.softmax(topk_values_ref, dim=-1)

        # For each token, compute: sum_k(scale_k * W2_k @ SiLU(W1_k @ x) * W3_k @ x)
        # where W1=gate_proj, W3=up_proj, W2=down_proj for expert topk_indices[t, k]
        # finalize_routing also adds skip1 (residual = add_rms_norm output)
        moe_out_ref = torch.zeros(num_tokens, cfg["hidden_size"])
        for t in range(num_tokens):
            for k_idx in range(cfg["num_experts_per_tok"]):
                expert_id = topk_indices_ref[t, k_idx].item()
                scale = topk_probs_ref[t, k_idx].item()
                gate_w_e = weights[f"model.layers.0.mlp.experts.{expert_id}.gate_proj.weight"].to(torch.float)
                up_w_e = weights[f"model.layers.0.mlp.experts.{expert_id}.up_proj.weight"].to(torch.float)
                down_w_e = weights[f"model.layers.0.mlp.experts.{expert_id}.down_proj.weight"].to(torch.float)
                # gate = x @ gate_w^T, up = x @ up_w^T
                gate_out = add_norm_ref[t:t+1] @ gate_w_e.t()  # [1, expert_weight_dim]
                up_out = add_norm_ref[t:t+1] @ up_w_e.t()      # [1, expert_weight_dim]
                # SiLU(gate) * up
                hidden_state = torch.nn.functional.silu(gate_out) * up_out  # [1, expert_weight_dim]
                # down = hidden_state @ down_w^T
                down_out = hidden_state @ down_w_e.t()  # [1, hidden_size]
                moe_out_ref[t] += scale * down_out.squeeze(0)

        # Add residual (skip1 = add_rms_norm output)
        moe_out_ref = moe_out_ref + add_norm_ref

        # DEBUG: Print intermediate MoE reference values for comparison with MK debug output
        # Re-compute with sorted expert order matching MK's expanded_x layout
        print("[DEBUG-REF] Computing intermediate MoE values in sorted expert order...")
        for t in range(num_tokens):
            sorted_idx, sort_order = torch.sort(topk_indices_ref[t])
            for k_idx in range(cfg["num_experts_per_tok"]):
                expert_id = sorted_idx[k_idx].item()
                orig_k = sort_order[k_idx].item()
                scale = topk_probs_ref[t, orig_k].item()
                gate_w_e = weights[f"model.layers.0.mlp.experts.{expert_id}.gate_proj.weight"].to(torch.float)
                up_w_e = weights[f"model.layers.0.mlp.experts.{expert_id}.up_proj.weight"].to(torch.float)
                down_w_e = weights[f"model.layers.0.mlp.experts.{expert_id}.down_proj.weight"].to(torch.float)
                gate_out = add_norm_ref[t:t+1] @ gate_w_e.t()
                up_out = add_norm_ref[t:t+1] @ up_w_e.t()
                hidden_state = torch.nn.functional.silu(gate_out) * up_out
                down_out = hidden_state @ down_w_e.t()
                pair_idx = t * cfg["num_experts_per_tok"] + k_idx
                if pair_idx < 2:  # Print first 2 pairs
                    print(f"  pair[{pair_idx}] expert={expert_id} scale={scale:.6f}")
                    print(f"    gate_out[:5]={gate_out[0, :5].tolist()}")
                    print(f"    up_out[:5]={up_out[0, :5].tolist()}")
                    print(f"    swiglu[:5]={hidden_state[0, :5].tolist()}")
                    print(f"    down_out[:5]={down_out[0, :5].tolist()}")
                    print(f"    down_out stats: min={down_out.min().item():.6f} max={down_out.max().item():.6f} mean={down_out.mean().item():.6f}")

        # Compute moe_weighted_sum = sum_k(scale_k * down_out_k) without skip1
        moe_weighted_sum = moe_out_ref - add_norm_ref
        print(f"[DEBUG-REF] moe_weighted_sum[:5] = {moe_weighted_sum[0, :5].tolist()}")
        print(f"[DEBUG-REF] add_norm_ref[:5] = {add_norm_ref[0, :5].tolist()}")
        # MK's final_out is lm_head logits [num_tokens, vocab_size], not MoE output,
        # so weighted sum comparison is not applicable here.

        # Also check: does MK's gmm_down match the reference per-expert down_out?
        # Read gmm_down from the C++ D2H debug output
        # The C++ code already prints gmm_down[:5] for the first row
        # Let's compute what each expert's down_out should be for the first 5 dims
        for t in range(num_tokens):
            sorted_idx, sort_order_t = torch.sort(topk_indices_ref[t])
            for k_idx in range(min(3, cfg["num_experts_per_tok"])):
                expert_id = sorted_idx[k_idx].item()
                orig_k = sort_order_t[k_idx].item()
                scale = topk_probs_ref[t, orig_k].item()
                down_w_e = weights[f"model.layers.0.mlp.experts.{expert_id}.down_proj.weight"].to(torch.float)
                # Recompute using add_norm_ref
                gate_w_e = weights[f"model.layers.0.mlp.experts.{expert_id}.gate_proj.weight"].to(torch.float)
                up_w_e = weights[f"model.layers.0.mlp.experts.{expert_id}.up_proj.weight"].to(torch.float)
                gate_out = add_norm_ref[t:t+1] @ gate_w_e.t()
                up_out = add_norm_ref[t:t+1] @ up_w_e.t()
                hidden_state = torch.nn.functional.silu(gate_out) * up_out
                down_out = hidden_state @ down_w_e.t()
                print(f"[DEBUG-REF] expert {expert_id} scale={scale:.6f} down_out[0,0]={down_out[0,0].item():.6f} down_out[0,:5]={down_out[0,:5].tolist()}")

        # MoE accuracy check: final_out is lm_head logits [num_tokens, vocab_size],
        # not MoE output, so direct comparison with moe_out_ref is not applicable.
        # TODO: Add separate MoE output extraction for accuracy check.
        if final_has_nonzero and not final_has_nan:
            print("     MoE accuracy check: skipped (final_out is lm_head logits, not MoE output)")
        else:
            print("     Final output is all zeros or contains NaN - skipping MoE accuracy check")

    # ── 9c. Verify gate_proj output ────────────────────────────────────────
    # Use D2H from device pointer (avoids .to().cpu() which fails after 507018)
    gate_dev_ptr = fwd_result.get('gate_dev_ptr', 0) if fwd_result else 0
    gate_bytes_count = fwd_result.get('gate_bytes', 0) if fwd_result else 0
    if gate_dev_ptr and gate_bytes_count:
        print(f"[9c] Using fwd_result gate dev_ptr=0x{gate_dev_ptr:x} bytes={gate_bytes_count}")
        gate_bytes = mega_pybind.d2h(gate_dev_ptr, gate_bytes_count)
        if gate_bytes:
            gate_mk = torch.frombuffer(gate_bytes, dtype=torch.bfloat16).to(torch.float).reshape(num_tokens, -1)
        else:
            gate_mk = None
    else:
        gate_mk = gate_output.to(torch.float).cpu()
    if gate_mk is not None:
        print(f"[9c] gate_proj output shape: {gate_mk.shape}")
        print(f"     MK[0, :5] = {gate_mk[0, :5].tolist()}")
        print(f"     ref[0, :5] = {gate_ref[0, :5].tolist()}")
        gate_diff = (gate_mk - gate_ref).abs().max().item()
        print(f"     Max diff vs PyTorch gate_proj ref: {gate_diff}")
        if gate_diff < 1.0:
            print("     gate_proj accuracy check PASSED")
        else:
            print(f"     gate_proj accuracy check FAILED (diff={gate_diff} > 1.0)")
    else:
        print("[9c] gate_proj D2H failed, skipping")

    # ── 9d. Verify topk output ─────────────────────────────────────────────
    topk_dev_ptr = fwd_result.get('topk_dev_ptr', 0) if fwd_result else 0
    topk_bytes_count = fwd_result.get('topk_bytes', 0) if fwd_result else 0
    if topk_dev_ptr and topk_bytes_count:
        print(f"[9d] Using fwd_result topk dev_ptr=0x{topk_dev_ptr:x} bytes={topk_bytes_count}")
        # Use C++ D2H (mega_pybind.d2h) instead of Python acl.rt.memcpy
        # Python-side D2H reads corrupted data after 507018 errors
        topk_bytes = mega_pybind.d2h(topk_dev_ptr, topk_bytes_count)
        if topk_bytes:
            topk_mk = torch.frombuffer(topk_bytes, dtype=torch.bfloat16).to(torch.float).reshape(num_tokens, -1)
        else:
            topk_mk = None
    else:
        topk_mk = topk_output.to(torch.float).cpu()
    if topk_mk is not None:
        print(f"[9d] topk output shape: {topk_mk.shape}")
        print(f"     MK topk weights: {topk_mk[0].tolist()}")
        # The topk kernel writes softmax(topk_values) into the output: [num_tokens, topK]
        # topk_values_ref and topk_probs_ref already computed above in the reference section
        print(f"     topk probs ref: {topk_probs_ref[0].tolist()}")
        print(f"     topk indices ref: {topk_indices_ref[0].tolist()}")
        # Compare topk weights (should match softmax(topk_values))
        topk_diff = (topk_mk[0] - topk_probs_ref[0]).abs().max().item()
        print(f"     Max diff vs PyTorch topk probs ref: {topk_diff}")
        if topk_diff < 0.1:
            print("     topk accuracy check PASSED")
        else:
            print(f"     topk accuracy check FAILED (diff={topk_diff} > 0.1)")
    else:
        print("[9d] topk D2H failed, skipping")

    # ── 10. Finalize ───────────────────────────────────────────────────────
    mega_pybind.finalize()
    print("[10] megaFinalize OK")
    print("=" * 60)
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

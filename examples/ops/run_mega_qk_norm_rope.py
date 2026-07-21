"""qk_norm_rope example — execute ``torch.ops.mk_triton.qk_norm_rope_update_kvcache``.

Usage::

    python examples/ops/run_mega_qk_norm_rope.py
"""

from __future__ import annotations
import os
import math
import torch
import torch_npu
import blockrt.ops  #  register torch.ops.mk_triton.* / torch.ops.mk_ascendc.*
from blockrt.runtime.tracer import DAGCapture


def run_qk_norm_rope(
    qkv: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    kv_lens: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    with DAGCapture() as cap:
        out = torch.ops.mk_triton.qk_norm_rope_update_kvcache(
            qkv, key_cache, value_cache, block_tables, kv_lens,
            q_norm_weight, k_norm_weight, cos, sin, eps,
        )
    dag = cap.build()
    dag.run()
    return out


def main() -> None:
    device_id = int(os.environ.get("DEVICE_ID", 0))
    torch.npu.set_device(device_id)
    device = torch.device("npu")

    # ── model config ────────────────────────────────────────────────────────
    B, S = 1, 1
    num_q_heads, num_kv_heads, head_dim = 32, 8, 128
    total_heads = num_q_heads + 2 * num_kv_heads  # 48
    num_blocks, page_size = 8, 16
    max_seq_len = 256

    # ── inputs ──────────────────────────────────────────────────────────────
    x = torch.randn(B, S, total_heads, head_dim, device=device, dtype=torch.bfloat16)
    key_cache = torch.randn(num_blocks, page_size, num_kv_heads, head_dim,
                            device=device, dtype=torch.bfloat16)
    value_cache = torch.randn(num_blocks, page_size, num_kv_heads, head_dim,
                              device=device, dtype=torch.bfloat16)
    block_tables = torch.arange(num_blocks, device=device, dtype=torch.int32).unsqueeze(0)
    kv_lens = torch.full((B,), S, device=device, dtype=torch.int32)

    q_norm_weight = torch.randn(head_dim, device=device, dtype=torch.bfloat16)
    k_norm_weight = torch.randn(head_dim, device=device, dtype=torch.bfloat16)

    # Precompute rotary embeddings
    freqs = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    cos = torch.cos(freqs).to(device)
    sin = torch.sin(freqs).to(device)
    eps = 1e-6

    print(f"  qkv:            {tuple(x.shape)}  ({x.dtype})")
    print(f"  key_cache:      {tuple(key_cache.shape)}  ({key_cache.dtype})")
    print(f"  value_cache:    {tuple(value_cache.shape)}  ({value_cache.dtype})")
    print(f"  block_tables:   {tuple(block_tables.shape)}  ({block_tables.dtype})")
    print(f"  kv_lens:        {tuple(kv_lens.shape)}  ({kv_lens.dtype})")

    # ── execute ─────────────────────────────────────────────────────────────
    out = run_qk_norm_rope(
        x, key_cache, value_cache, block_tables, kv_lens,
        q_norm_weight, k_norm_weight, cos, sin, eps,
    )

    print(f"  q_norm_rope:    {tuple(out.shape)}  ({out.dtype})")
    print("  DAG mega-kernel execution done.")


if __name__ == "__main__":
    main()

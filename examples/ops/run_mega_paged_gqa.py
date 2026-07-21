"""paged_gqa example — execute ``torch.ops.mk_triton.paged_gqa`` (decode).

Usage::

    python examples/ops/run_mega_paged_gqa.py
"""

from __future__ import annotations
import os
import math
import torch
import torch_npu
import blockrt.ops  #  register torch.ops.mk_triton.* / torch.ops.mk_ascendc.*
from blockrt.runtime.tracer import DAGCapture


def run_paged_gqa(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    kv_lens: torch.Tensor,
    sm_scale: float = 1.0,
    soft_cap: float = 0.0,
) -> torch.Tensor:
    with DAGCapture() as cap:
        out = torch.ops.mk_triton.paged_gqa(
            q, key_cache, value_cache, block_tables, kv_lens,
            sm_scale, soft_cap,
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
    num_blocks, page_size = 8, 64

    # ── inputs ──────────────────────────────────────────────────────────────
    q = torch.randn(B, S, num_q_heads, head_dim, device=device, dtype=torch.bfloat16)
    key_cache = torch.randn(num_blocks, page_size, num_kv_heads, head_dim,
                            device=device, dtype=torch.bfloat16)
    value_cache = torch.randn(num_blocks, page_size, num_kv_heads, head_dim,
                              device=device, dtype=torch.bfloat16)
    block_tables = torch.arange(num_blocks, device=device, dtype=torch.int32).unsqueeze(0)
    kv_lens = torch.full((B,), S, device=device, dtype=torch.int32)

    sm_scale = 1.0 / math.sqrt(head_dim)
    soft_cap = 0.0

    print(f"  q:              {tuple(q.shape)}  ({q.dtype})")
    print(f"  key_cache:      {tuple(key_cache.shape)}  ({key_cache.dtype})")
    print(f"  value_cache:    {tuple(value_cache.shape)}  ({value_cache.dtype})")
    print(f"  block_tables:   {tuple(block_tables.shape)}  ({block_tables.dtype})")
    print(f"  kv_lens:        {tuple(kv_lens.shape)}  ({kv_lens.dtype})")
    print(f"  sm_scale:       {sm_scale:.6f}")

    # ── execute ─────────────────────────────────────────────────────────────
    out = run_paged_gqa(
        q, key_cache, value_cache, block_tables, kv_lens,
        sm_scale, soft_cap,
    )

    print(f"  attn_out:       {tuple(out.shape)}  ({out.dtype})")
    print("  DAG mega-kernel execution done.")


if __name__ == "__main__":
    main()

"""matmul example — execute ``torch.ops.mk_triton.matmul`` and verify against PyTorch.

Usage::

    python python/examples/ops/run_allreduce.py
"""

from __future__ import annotations
import os
import torch
import torch.distributed as dist
# Register torch.ops.mk_triton.* / torch.ops.mk_ascendc.*
import blockrt.ops.ascendc
from blockrt.runtime.tracer import DAGCapture
from blockrt.dist.utils import init_shemm, create_shmem_tensor


def run_allreduce(x: torch.Tensor) -> torch.Tensor:
    """Execute matmul via the custom ``torch.ops.mk_triton.matmul`` op."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    out = torch.ops.ascendmk.allreduce_shmem(x, rank, world_size)
    return out
    
def main() -> None:
    import torch.distributed as dist
    # ── input shapes ──────────────────────────────────────────────────────
    rank = dist.get_rank()
    x = torch.randn((16, 1, 4096), dtype=torch.bfloat16, device=torch.npu.current_device())
    print(f"  x:       {tuple(x.shape)}  ({x.dtype})")
    dist.barrier()
    # ── execute ───────────────────────────────────────────────────────────
    out = run_allreduce(x)

    # ── verify against torch ──────────────────────────────────────────────
    golden = x.clone()
    dist.all_reduce(golden, op=dist.ReduceOp.SUM)
    
    max_diff = (out - golden).abs().max().item()
    ok = torch.allclose(out, golden, atol=1e-2, rtol=1e-2)

    print(f"\n  ref:       {tuple(golden.shape)}  (torch F.linear)")
    print(f"  max diff:  {max_diff:.6e}")
    print(f"  match:     {'OK' if ok else 'FAIL'}")


if __name__ == "__main__":
    import torch.distributed as dist
    from blockrt.dist.utils import init_shemm
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    init_shemm(rank, world_size)

    main()
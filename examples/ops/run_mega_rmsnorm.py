"""rmsnorm example — execute ``torch.ops.mk_triton.rmsnorm`` via megakernel and verify.

Usage::

    python examples/ops/run_mega_rmsnorm.py
"""

from __future__ import annotations

import os

import torch
import torch_npu

import blockrt.ops  #  registers torch.ops.mk_triton.* / torch.ops.mk_ascendc.*
from blockrt.runtime.tracer import DAGCapture


def rmsnorm_ref(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Reference: row-wise RMS normalization."""
    rms = torch.sqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + eps)
    return (x.float() / rms * weight.float()).to(x.dtype)


def run_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Execute rmsnorm via DAG capture + megakernel runtime."""
    with DAGCapture() as cap:
        out = torch.ops.mk_triton.rmsnorm(x, weight, eps)
    dag = cap.build()
    dag.run()
    return out


def main() -> None:
    device_id = int(os.environ.get("DEVICE_ID", 0))
    torch.npu.set_device(device_id)
    device = torch.device("npu")

    # ── input shapes ──────────────────────────────────────────────────────
    batch, features = 4, 256
    eps = 1e-6

    x = torch.randn(batch, features, device=device, dtype=torch.bfloat16)
    weight = torch.randn(features, device=device, dtype=torch.bfloat16)

    print(f"  x:       {tuple(x.shape)}  ({x.dtype})")
    print(f"  weight:  {tuple(weight.shape)}  ({weight.dtype})")
    print(f"  eps:     {eps}")

    # ── execute ───────────────────────────────────────────────────────────
    out = run_rmsnorm(x, weight, eps)
    print(f"  output:  {tuple(out.shape)}  ({out.dtype})")

    # ── verify against reference ──────────────────────────────────────────
    ref = rmsnorm_ref(x, weight, eps)
    max_diff = (out.float() - ref.float()).abs().max().item()
    ok = torch.allclose(out.float(), ref.float(), atol=1e-2, rtol=1e-2)

    print(f"\n  ref:       {tuple(ref.shape)}  (rmsnorm)")
    print(f"  max diff:  {max_diff:.6e}")
    print(f"  match:     {'OK' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()

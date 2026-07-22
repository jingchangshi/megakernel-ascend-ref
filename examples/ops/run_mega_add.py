"""add example — execute ``torch.ops.mk_triton.add`` via megakernel and verify.

Usage::

    python examples/ops/run_mega_add.py
"""

from __future__ import annotations

import os

import torch
import torch_npu

import blockrt.ops  #  registers torch.ops.mk_triton.* / torch.ops.mk_ascendc.*
from blockrt.runtime.tracer import DAGCapture


def run_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Execute add via DAG capture + megakernel runtime."""
    with DAGCapture() as cap:
        out = torch.ops.mk_triton.add(x, y)
    dag = cap.build()
    dag.run()
    return out


def main() -> None:
    device_id = int(os.environ.get("DEVICE_ID", 0))
    torch.npu.set_device(device_id)
    device = torch.device("npu")

    # ── input shapes ──────────────────────────────────────────────────────
    batch, features = 4, 256

    x = torch.randn(batch, features, device=device, dtype=torch.bfloat16)
    y = torch.randn(batch, features, device=device, dtype=torch.bfloat16)

    print(f"  x:  {tuple(x.shape)}  ({x.dtype})")
    print(f"  y:  {tuple(y.shape)}  ({y.dtype})")

    # ── execute ───────────────────────────────────────────────────────────
    out = run_add(x, y)
    print(f"  output:  {tuple(out.shape)}  ({out.dtype})")

    # ── verify against torch ──────────────────────────────────────────────
    ref = (x.float() + y.float()).to(torch.bfloat16)
    max_diff = (out.float() - ref.float()).abs().max().item()
    ok = torch.allclose(out.float(), ref.float(), atol=1e-2, rtol=1e-2)

    print(f"\n  ref:       {tuple(ref.shape)}  (x + y)")
    print(f"  max diff:  {max_diff:.6e}")
    print(f"  match:     {'OK' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()

"""fused_swiglu example — ``torch.ops.mk_triton.fused_swiglu`` via megakernel.

Usage::

    python examples/ops/run_mega_fused_swiglu.py
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import torch_npu

import blockrt.ops  #  registers torch.ops.mk_triton.* / torch.ops.mk_ascendc.*
from blockrt.runtime.tracer import DAGCapture


def fused_swiglu_ref(
    x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor
) -> torch.Tensor:
    """Reference: silu(x @ w_gate.T) * (x @ w_up.T)."""
    gate = F.linear(x.float(), w_gate.float())
    up = F.linear(x.float(), w_up.float())
    return (F.silu(gate) * up).to(x.dtype)


def run_fused_swiglu(
    x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor
) -> torch.Tensor:
    """Execute fused_swiglu via DAG capture + megakernel runtime."""
    with DAGCapture() as cap:
        out = torch.ops.mk_triton.fused_swiglu(x, w_gate, w_up)
    dag = cap.build()
    dag.run()
    return out


def main() -> None:
    device_id = int(os.environ.get("DEVICE_ID", 0))
    torch.npu.set_device(device_id)
    device = torch.device("npu")

    # ── input shapes ──────────────────────────────────────────────────────
    M, K, N = 4, 256, 512

    x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    w_gate = torch.randn(N, K, device=device, dtype=torch.bfloat16)
    w_up = torch.randn(N, K, device=device, dtype=torch.bfloat16)

    print(f"  x:       {tuple(x.shape)}  ({x.dtype})")
    print(f"  w_gate:  {tuple(w_gate.shape)}  ({w_gate.dtype})")
    print(f"  w_up:    {tuple(w_up.shape)}  ({w_up.dtype})")

    # ── execute ───────────────────────────────────────────────────────────
    out = run_fused_swiglu(x, w_gate, w_up)
    print(f"  output:  {tuple(out.shape)}  ({out.dtype})")

    # ── verify against reference ──────────────────────────────────────────
    ref = fused_swiglu_ref(x, w_gate, w_up)
    max_diff = (out.float() - ref.float()).abs().max().item()
    ok = torch.allclose(out.float(), ref.float(), atol=1e-2, rtol=1e-2)

    print(f"\n  ref:       {tuple(ref.shape)}  (silu(x·w_gate)*x·w_up)")
    print(f"  max diff:  {max_diff:.6e}")
    print(f"  match:     {'OK' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()

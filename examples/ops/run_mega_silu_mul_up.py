"""silu_mul_up example — ``torch.ops.mk_triton.silu_mul_up`` via megakernel.

Usage::

    python examples/ops/run_mega_silu_mul_up.py
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import torch_npu

import blockrt.ops  #  registers torch.ops.mk_triton.* / torch.ops.mk_ascendc.*
from blockrt.runtime.tracer import DAGCapture


def silu_mul_up_ref(gate_up: torch.Tensor) -> torch.Tensor:
    """Reference: chunk gate_up → silu(gate) * up."""
    gate, up = gate_up.float().chunk(2, dim=-1)
    return (F.silu(gate) * up).to(gate_up.dtype)


def run_silu_mul_up(gate_up: torch.Tensor) -> torch.Tensor:
    """Execute silu_mul_up via DAG capture + megakernel runtime."""
    with DAGCapture() as cap:
        out = torch.ops.mk_triton.silu_mul_up(gate_up)
    dag = cap.build()
    dag.run()
    return out


def main() -> None:
    device_id = int(os.environ.get("DEVICE_ID", 0))
    torch.npu.set_device(device_id)
    device = torch.device("npu")

    # ── input shapes ──────────────────────────────────────────────────────
    M, N = 4, 256

    gate_up = torch.randn(M, 2 * N, device=device, dtype=torch.bfloat16)

    print(f"  gate_up:  {tuple(gate_up.shape)}  ({gate_up.dtype})")

    # ── execute ───────────────────────────────────────────────────────────
    out = run_silu_mul_up(gate_up)
    print(f"  output:   {tuple(out.shape)}  ({out.dtype})")

    # ── verify against reference ──────────────────────────────────────────
    ref = silu_mul_up_ref(gate_up)
    max_diff = (out.float() - ref.float()).abs().max().item()
    ok = torch.allclose(out.float(), ref.float(), atol=1e-2, rtol=1e-2)

    print(f"\n  ref:       {tuple(ref.shape)}  (silu(gate)*up)")
    print(f"  max diff:  {max_diff:.6e}")
    print(f"  match:     {'OK' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()

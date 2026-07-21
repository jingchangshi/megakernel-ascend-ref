"""matmul example — execute ``torch.ops.mk_triton.matmul`` and verify against PyTorch.

Usage::

    python examples/ops/run_mega_matmul.py
"""

from __future__ import annotations
import os
import torch
# Register torch.ops.mk_triton.* / torch.ops.mk_ascendc.*
import blockrt.ops
from blockrt.runtime.tracer import DAGCapture

def run_matmul(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Capture and execute matmul via the megakernel runtime."""
    
    print(f"[ljj----] {x.size()=}  {weight.size()=}")
    with DAGCapture() as cap:
        out = torch.ops.mk_triton.matmul(x, weight)
        # 
        # out = torch.ops.mk_ascendc.matmul(x, weight.t())
    print(f"[ljj----] {x.size()=}  {weight.size()=} {out.size()=}")
    runtime = cap.build()
    runtime.run()
    return out
    
def main() -> None:
    device_id = int(os.environ.get("DEVICE_ID", 0))
    torch.npu.set_device(device_id)
    device = torch.device("npu")

    # ── input shapes ──────────────────────────────────────────────────────
    batch, seq_len = 2, 16
    in_features = 256
    out_features = 512

    x = torch.randn(batch, seq_len, in_features, device=device, dtype=torch.bfloat16)
    weight = torch.randn(out_features, in_features, device=device, dtype=torch.bfloat16)

    print(f"  x:       {tuple(x.shape)}  ({x.dtype})")
    print(f"  weight:  {tuple(weight.shape)}  ({weight.dtype})")

    # ── execute ───────────────────────────────────────────────────────────
    out = run_matmul(x, weight)
    print(f"  output:  {tuple(out.shape)}  ({out.dtype})")

    # ── verify against torch ──────────────────────────────────────────────
    ref = torch.nn.functional.linear(x.float(), weight.float()).to(torch.bfloat16)
    max_diff = (out.float() - ref.float()).abs().max().item()
    ok = torch.allclose(out.float(), ref.float(), atol=1e-2, rtol=1e-2)

    print(f"\n  ref:       {tuple(ref.shape)}  (torch F.linear)")
    print(f"  max diff:  {max_diff:.6e}")
    print(f"  match:     {'OK' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
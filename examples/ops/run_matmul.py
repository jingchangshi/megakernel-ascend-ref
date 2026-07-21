"""matmul example — execute ``torch.ops.mk_triton.matmul`` and verify against PyTorch.

Usage::

    python python/examples/ops/run_matmul.py
"""

from __future__ import annotations

import torch

# Register torch.ops.mk_triton.* / torch.ops.mk_ascendc.*
import blockrt.ops

def get_device() -> torch.device:
    """CUDA / NPU device for GPU-dependent tests."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        import torch_npu

        if torch.npu.is_available():
            return torch.device("npu")
    except ImportError:
        pass
    return torch.device("cpu")


def run_matmul(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Execute matmul via the custom ``torch.ops.mk_triton.matmul`` op."""
    return torch.ops.mk_triton.matmul(x, weight)


def main() -> None:
    device = get_device()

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

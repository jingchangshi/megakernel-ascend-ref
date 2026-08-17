"""``grouped_matmul_w4a8`` — AscendC W4A8 grouped matmul (FP8 × FP4 → FP16).

Under DAG capture records an ``OpNode`` carrying the pre-compiled kernel
bundle.  Eager mode is **not** supported (no ``blockrt_ops`` pybind exists).

Requires Ascend 950 (Catlass ``MmadA8W4Mx``).
"""

from typing import Dict, Optional, Tuple

import torch
from torch import Tensor

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.ops.registry import _get_capture_context

from blockrt.constants import kernel_object_path


# ── Meta (abstract) impl for PT2 shape inference ──────────────────────────
@torch.library.impl_abstract("mk_ascendc::grouped_matmul_w4a8")
def _meta_grouped_matmul_w4a8(x, w, group_list, scale_a, scale_b, num_experts):
    M, N = x.shape[0], w.shape[1]
    return x.new_empty(M, N, dtype=torch.float16)


# ── Pre-compiled AscendC kernel .o ──────────────────────────────────────────
_KERNEL_O = kernel_object_path("grouped_matmul_w4a8")
_KERNEL_NAME = "tiled_grouped_matmul_w4a8"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.GROUPEDMATMULW4A8,
    kernel_type=KernelType.AscendC_MIX,
)


def _impl_grouped_matmul_w4a8(
    x: Tensor,
    w: Tensor,
    group_list: Tensor,
    scale_a: Tensor,
    scale_b: Tensor,
    expert_depend: Tensor,
    num_experts: int,
    tile_n: int = 256,
    gate_up: bool = False
) -> Tuple[Tensor, Tensor]:
    """Capture-aware AscendC W4A8 grouped matmul.

    Args:
        x:          Activation  [M, K] FP8_E4M3.
        w:          Weights     [num_experts, N, K] packed as Weight4BitnZ (FP4).
        group_list: Expert row  [num_experts] int64 — cumsum of rows per expert.
        scale_a:    Activation  [M, ceil(K/32)] FP8_E8M0 per-block scale.
        scale_b:    Weight      [num_experts, N, ceil(K/32)] FP8_E8M0 scale.
        num_experts: Number of experts (groups).
        tile_n:     N-tile size for kernel (default 256).

    Returns:
        y: [M, N] FP16 output.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        M = x.shape[0]
        if gate_up:
            N = w.shape[2] * w.shape[3] * 2
        else:
            N = w.shape[2] * w.shape[3]
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        expert = torch.empty_like(group_list, device=x.device)
        opnode = OpNode.from_capture(
            op_name="tiled_grouped_matmul_gateup_w4a8" if gate_up else "tiled_grouped_matmul_down_w4a8",
            inputs=[x, w, group_list, scale_a, scale_b, expert_depend],
            outputs=[out, expert],
            kernel_bundle=_kernel_bundle,
            attrs={"num_experts": num_experts, "tile_n": tile_n},
        )
        return ctx.record(opnode)

    raise NotImplementedError(
        "grouped_matmul_w4a8: eager mode not available — use DAG capture."
    )

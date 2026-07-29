"""``moe_finalize_routing_v2`` — AscendC MoE finalize routing (v2).

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

from typing import List

import torch
from torch import Tensor

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.ops.registry import _get_capture_context
from pathlib import Path

from blockrt.ops.ascendc import blockrt_ops

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
from blockrt.constants import kernel_object_path
_KERNEL_O = kernel_object_path("moe_finalize_routing_v2")
_KERNEL_NAME = "mega_moe_finalize_routing_v2"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.UNKNOWN,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_moe_finalize_routing_v2(
    expanded_x: Tensor,
    expanded_row_idx: Tensor,
    skip1: Tensor,
    skip2: Tensor,
    bias: Tensor,
    scales: Tensor,
    expert_idx: Tensor,
    user_ws: Tensor,
) -> Tensor:
    """Capture-aware AscendC moe_finalize_routing_v2.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying ``mega_moe_finalize_routing_v2`` and returns a placeholder.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        # Kernel combines K experts per token → output has N rows
        out = torch.empty(scales.size(0), expanded_x.size(-1),
                            dtype=expanded_x.dtype, device=expanded_x.device)
        
        expanded_x_reshape = expanded_x.view((scales.shape[0], int(expanded_x.shape[0] / scales.shape[0]), expanded_x.size(-1)))
        scales_reshape = scales.view(scales.numel())
        print(f"[_impl_moe_finalize_routing_v2]{expanded_x_reshape.shape=}", flush=True)
        print(f"[_impl_moe_finalize_routing_v2]{scales_reshape.shape=}", flush=True)
        opnode = OpNode.from_capture(
            op_name="moe_finalize_routing_v2",
            inputs=[expanded_x_reshape, expanded_row_idx, skip1, skip2, bias, scales_reshape, expert_idx, user_ws],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
            attrs={'skip2_is_null': int(skip2.numel() == 0), 'bias_is_null': int(bias.numel() == 0)},
            #attrs={'skip1_is_null': int(1), 'skip2_is_null': int(1), 'bias_is_null': int(1)},
        )
        return ctx.record(opnode)

    return blockrt_ops.moe_finalize_routing_v2(
        expanded_x, expanded_row_idx, skip1, skip2,
        bias, scales, expert_idx, user_ws)

"""``moe_init_routing`` — AscendC MoE initial routing (gather).

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

from typing import List, Tuple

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
_KERNEL_O = kernel_object_path("moe_init_routing_v3")
_KERNEL_NAME = "moe_init_routing_v3"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.MoeInitRouting,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_moe_init_routing(
    x: Tensor, expert_idx: Tensor, workspace: Tensor, num_experts: int
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Capture-aware AscendC moe_init_routing.

    Returns ``(expanded_x, expanded_row_idx, expanded_expert_idx)``.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      and returns placeholder outputs.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        num_tokens, hidden_size = x.shape
        top_k = expert_idx.shape[-1]
        total = num_tokens * top_k
        expanded_x = torch.empty(
            total, hidden_size, dtype= torch.uint8, device=x.device)
        expanded_row_idx = torch.empty(
            total, dtype = torch.int32, device=x.device)
        expanded_expert_idx = torch.empty(
            num_experts, dtype = torch.int64, device=x.device)
        expanded_scale = torch.empty(
            total, int(hidden_size // 32) , 2, dtype = torch.uint8, device=x.device)
        opnode = OpNode.from_capture(
            op_name="moe_init_routing_v3",
            inputs=[x, expert_idx, workspace],
            outputs=[expanded_x, expanded_row_idx, expanded_expert_idx, expanded_scale],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.moe_init_routing(x, expert_idx, workspace)

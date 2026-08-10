"""``swiglu`` — AscendC SwiGLU activation.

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
_KERNEL_O = kernel_object_path("swiglu_group_quant")
_KERNEL_NAME = "swiglu_group_quant"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.SWIGLU_GROUP_QUANT,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_swiglu_group_quant(x: Tensor, dim: int = -1, expert_num: int = 256, block_in: int = 32) -> tuple[Tensor, Tensor, Tensor]:
    """Capture-aware AscendC swiglu.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying ``mega_swiglu`` and returns a placeholder output.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    dim2 = 2
    ctx = _get_capture_context()
    if ctx is not None:
        y = torch.empty(x.shape[0], int(x.shape[1] / 2),
                          dtype=torch.float8_e4m3fn, device=x.device)
        yScale = torch.empty([x.shape[0], int(x.shape[1] / 2 / block_in), dim2] ,
                                  dtype=torch.float8_e8m0fnu, device=x.device)
        yOrigin = torch.empty(x.shape[0], int(x.shape[1] / 2),
                                  dtype=torch.bfloat16, device=x.device)
        opnode = OpNode.from_capture(
            op_name="swiglu_group_quant",
            inputs=[x],
            outputs=[y, yScale, yOrigin],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.swiglu_group_quant(x)

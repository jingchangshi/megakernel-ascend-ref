"""``scatter_update`` — AscendC inplace update.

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
_KERNEL_O = kernel_object_path("scatter_update")
_KERNEL_NAME = "mega_scatter_update"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.SCATTERUPDATE,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_scatter_update(
        Data: Tensor, Indices: Tensor, Updates: Tensor
) -> Tensor:
    """Capture-aware AscendC scatter_update.

    Returns ``out``.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      and returns placeholder outputs.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    ctx = _get_capture_context()
    if ctx is not None:
        y = torch.empty_like(Data).set_(Data.untyped_storage()).reshape(Data.shape)
        opnode = OpNode.from_capture(
            op_name="scatter_update",
            inputs=[Data, Indices, Updates],
            outputs=[y],
            kernel_bundle=_kernel_bundle,
        )
        return ctx.record(opnode)

    return blockrt_ops.scatter_update(Data, Indices, Updates)

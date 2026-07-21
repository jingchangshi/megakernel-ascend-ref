"""``allreduce`` — AscendC shared-memory ring allreduce.

Under DAG capture records an ``OpNode`` with the pre-compiled kernel bundle.
In eager mode calls the C++ host wrapper directly via pybind11.
"""

from typing import List

import torch
from torch import Tensor
import torch.distributed as dist

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.ops.registry import _get_capture_context
from pathlib import Path

from blockrt.ops.ascendc import blockrt_ops

# ── Pre-compiled AscendC kernel .o (CMake → ccec) ────────────────────────────
from blockrt.constants import kernel_object_path
_KERNEL_O = kernel_object_path("allreduce_shmem", "allreduce_kernel")
_KERNEL_NAME = "mega_allreduce"
MB = 1024 * 1024


_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.UNKNOWN,
    kernel_type=KernelType.AscendC_VEC,
)


def _impl_allreduce(x: torch.Tensor) -> torch.Tensor:
    """Capture-aware AscendC allreduce.

    - Under :class:`~blockrt.runtime.tracer.DAGCapture`: records an ``OpNode``
      carrying ``mega_allreduce`` and returns a placeholder output.
    - In eager mode: calls the C++ host wrapper via pybind11.
    """
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    ctx = _get_capture_context()
    if ctx is not None:
        out = torch.empty_like(x)
        # todo: use global buffer
        from blockrt.dist.utils import create_shmem_tensor
        shmem_tensor = create_shmem_tensor([100 * MB], dtype=x.dtype, device_id=rank)
        opnode = OpNode.from_capture(
            op_name="all_reduce",
            inputs=[x, shmem_tensor],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
            attrs={'rank': rank, 'rank_size': world_size, 'use_shmem': 1},
        )
        return ctx.record(opnode)

    return blockrt_ops.allreduce_shmem(x, rank, world_size)

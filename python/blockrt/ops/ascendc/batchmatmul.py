"""``batchmatmul`` — Quantized matrix multiply (stub).

Maps to AscendC ``QuantBatchMatmulV3`` / ``QuantBatchMatmulV4``::

    V3 (FP8×FP8): x[M,K] × w[N,K] → [M,N]  (2D weight)
    V4 (FP8×FP4): x[M,K] × w[nz]   → [M,N]  (4D NZ weight)

Weight formats:
    V3: ``[N, K]`` FP8,  w_scale ``[N, ceil(K/64), 2]``
    V4: ``[N/16, K/32, 16, 32]`` FP4 NZ,  w_scale ``[N, ceil(K/64), 2]``

Under DAG capture records an ``OpNode`` carrying a kernel bundle.
Eager mode is **not** supported (stub-only until the real kernel is ready).
"""

import torch
from torch import Tensor

from blockrt.opnode import OpNode
from blockrt.opnode.kernel import KernelBundle
from blockrt.opnode.types import KernelType, OpType
from blockrt.ops.registry import _get_capture_context

from blockrt.constants import kernel_object_path

from blockrt.dist.utils import create_shmem_tensor

# ── Real kernel: reuse matmulA5_w4a8 (A8W4 MX batched matmul) ──────────────
_KERNEL_O = kernel_object_path("matmulA5_w4a8")
_KERNEL_NAME = "tiled_matmulA5_w4a8"

_kernel_bundle = KernelBundle(
    kernel_fn=_KERNEL_O,
    kernel_name=_KERNEL_NAME,
    op_type=OpType.BATCHMATMUL,
    kernel_type=KernelType.AscendC_MIX,
)


def _impl_batchmatmul(x: Tensor, w: Tensor, w_scale: Tensor, x_scale: Tensor, rankSize: int) -> Tensor:
    """Capture-aware quantized matmul.

    Args:
        x:       FP8 activation ``[M, K]``.
        w:       Quantized weight — V3: ``[N, K]`` FP8, V4: ``[N/16,K/32,16,32]`` FP4 NZ.
        w_scale: E8M0 per-block weight scales.
        x_scale: E8M0 per-block activation scales.

    Returns:
        Output ``[M, N]`` (bfloat16).
    """
    ctx = _get_capture_context()
    if ctx is not None:
        M, K = x.shape
        if w.ndim == 4:
            N = w.shape[0] * w.shape[2]
        else:
            N = w.shape[0]
        if rankSize > 1:
            shmem = create_shmem_tensor()
            out = shmem[:M * N].reshape(M, N)
        else:
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)

        opnode = OpNode.from_capture(
            op_name="matmulA5_w4a8",
            inputs=[x, w, w_scale, x_scale],
            outputs=[out],
            kernel_bundle=_kernel_bundle,
        )
        ctx.record(opnode)
        return out

    raise NotImplementedError(
        "batchmatmul: eager mode not available — use DAG capture."
    )

"""Shared ``OpNode`` and supporting types — used by both ``blockrt.runtime`` and
``blockrt.runtime``, breaking their circular dependency.
"""

from blockrt.opnode.kernel import KernelBundle, KernelHashInfo
from blockrt.opnode.opnode import OpNode, _resolve_tensor, _resolve_tensor_id
from blockrt.opnode.types import (
    KernelType,
    OpType,
    is_triton_kernel,
    is_ascendc_kernel,
)

__all__ = [
    "OpNode",
    "KernelBundle",
    "KernelHashInfo",
    "KernelType",
    "OpType",
    "_resolve_tensor",
    "_resolve_tensor_id",
]

"""Supporting types for ``OpNode`` — kernel configs, block regions, enums."""

from __future__ import annotations
from enum import IntEnum

TRITON_FLAG = 0x0100


class KernelType(IntEnum):
    CUBE = 0
    VEC = 1
    MIX = 2
    AscendC_CUBE = CUBE
    AscendC_VEC = VEC
    AscendC_MIX = MIX
    TRITON_CUBE = TRITON_FLAG | CUBE
    TRITON_VEC = TRITON_FLAG | VEC
    TRITON_MIX = TRITON_FLAG | MIX


def is_ascendc_kernel(kernel_type):
    return not (kernel_type & TRITON_FLAG)


def is_triton_kernel(kernel_type):
    return kernel_type & TRITON_FLAG


class OpType(IntEnum):
    MATMUL = 0
    ELEMENTWISE = 1
    SWIGLU = 2
    MoeInitRouting = 3
    GROUPEDMATMUL = 4
    RMSNorm = 5
    Rope = 6
    Reshape = 7
    FlashAttention = 8
    ADDRMSNORM = 9
    FAKE = 10
    MATMULMXFP8 = 11
    MATMULROPE = 12
    RMSNORMDYNAMICMXFP8 = 13
    RMSNORMROPESCATTER = 14
    QUANTLIGHTNINGINDEXER =15
    KVQUANTSPARSEFLASHATTENTION = 16
    GROUPEDMATMULW4A8 = 17
    MOE_GATING_TOPK = 18
    SWIGLU_GROUP_QUANT = 19
    BATCHMATMUL = 20
    DYNAMICMXQUANT = 21
    MATMULW4A8 = 22
    DYNAMIC_QUANT_V2 = 23
    LAYERNORMV4 = 24
    SCATTERUPDATE = 25
    MATMULTRANSPOSE = 26
    MATMULMXFP8TRANSB = 27
    MATMULF32BF16 = 28
    INDEXER_ROPE = 29
    ARGMAX = 30
    UNKNOWN = 31

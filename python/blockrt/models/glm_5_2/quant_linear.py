"""MXFP8 quantized linear layer for W4A8 MLP.

Weights are loaded from 4-bit checkpoint (stored as MX4 or other W4 format)
and dequantized to FP8 during loading.  Activations are dynamically quantized
to FP8 by ``rms_norm_dynamic_mxfp8`` (fused with the preceding layer-norm) or
by a standalone ``dynamic_quant_mxfp8`` operator.

Forward::

    x_fp8 (FP8)  → matmul_mxfp8 → y (FP32/BF16)
    w_fp8 (FP8)  ↑
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


class MXFP8Linear(nn.Module):
    """Linear layer with MXFP8 weights and FP8 * FP8 matmul.

    Args:
        in_features: Input dimension.
        out_features: Output dimension.
        block_size: MX block size for quantization (default 32).
    """

    def __init__(self, in_features: int, out_features: int, block_size: int = 32):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size

        # Weights stored as FP8 (E4M3) — loaded from W4 checkpoint then dequantized
        n_blocks = (out_features + block_size - 1) // block_size
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.uint8),
            requires_grad=False,
        )
        # Per-block scale (e8m0 format)
        self.weight_scale = nn.Parameter(
            torch.empty(out_features, n_blocks, dtype=torch.uint8),
            requires_grad=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Forward: FP8 * FP8 matmul → BF16 output.

        Args:
            x: Input activation already in FP8 (e.g. from rms_norm_dynamic_mxfp8).
               Shape ``[*, in_features]``.

        Returns:
            BF16 tensor of shape ``[*, out_features]``.
        """
        orig_shape = x.shape
        #print(f"MXFP8Linear{x.shape=}", flush=True)
        x_2d = x.reshape(-1, self.in_features)
        #print(f"MXFP8Linear{x_2d.shape=}", flush=True)

        # matmul_mxfp8: A 2D FP8, B 4D(nz) FP8 → FP32
        # B needs to be reshaped to N * nz format for the kernel
        # dequantScaleA=1.0 means A is already-scaled (scale baked into the value)
        # weight_scale is the per-block dequant scale for weights

        # For now, use a simpler path: cast → FP32 matmul fallback
        # until matmul_mxfp8 supports 2D * 2D directly
        if x_2d.dtype == torch.float8_e4m3fn:
            x_bf16 = x_2d.to(torch.bfloat16)
        else:
            x_bf16 = x_2d

        w_bf16 = self.weight.to(torch.bfloat16)
        out = torch.matmul(x_bf16, w_bf16.t())
        #print(f"MXFP8Linear{out.shape=}", flush=True)
        return out.reshape(*orig_shape[:-1], self.out_features)


class MXFP8GroupedLinear(nn.Module):
    """Grouped (MoE) linear with MXFP8 weights.

    For use with ``grouped_matmul`` — weights are ``[num_experts, out, in]``
    in FP8 format.
    """

    def __init__(
        self,
        num_experts: int,
        in_features: int,
        out_features: int,
        block_size: int = 32,
        is_gate_up: bool = False,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size
        self.is_gate_up = is_gate_up

        actual_out = out_features * 2 if is_gate_up else out_features
        self.weight = nn.Parameter(
            torch.empty(num_experts, actual_out, in_features, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        n_blocks = (out_features + block_size - 1) // block_size
        self.weight_scale = nn.Parameter(
            torch.empty(num_experts, n_blocks, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )

    def forward(self, x: Tensor, expert_idx: Tensor) -> Tensor:
        """Forward with grouped_matmul, dequantizing weights on the fly.

        TODO: Replace with ``grouped_matmul_mxfp8`` once available.
        """
        w_bf16 = self.weight.to(torch.bfloat16)
        return torch.ops.mk_ascendc.grouped_matmul(x, w_bf16, expert_idx)

class W4A8GroupedLinear(nn.Module):
    """Grouped (MoE) linear with W4A8 weights.

    For use with ``grouped_matmul`` — weights are ``[num_experts, out, in]``
    in FP8 format.
    """

    def __init__(
        self,
        num_experts: int,
        in_features: int,
        out_features: int,
        block_size: int = 32,
        is_gate_up: bool = False,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size
        self.is_gate_up = is_gate_up

        actual_out = out_features * 2 if is_gate_up else out_features
        self.weight = nn.Parameter(
            torch.empty(num_experts, actual_out, in_features, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        n_blocks = (out_features + block_size - 1) // block_size
        self.weight_scale = nn.Parameter(
            torch.empty(num_experts, n_blocks, dtype=torch.float4_e2m1fn_x2),
            requires_grad=False,
        )
        self.num_experts = num_experts
        self.a_scale = None

    def forward(self, x: Tensor, expert_idx: Tensor) -> Tensor:
        """Forward with grouped_matmul, dequantizing weights on the fly.

        TODO: Replace with ``grouped_matmul_mxfp8`` once available.
        """
        if self.a_scale is None:
            self.a_scale = torch.ones([x.shape[0], int(x.shape[1] / self.block_size)], dtype=torch.float8_e8m0fnu)
        return torch.ops.mk_ascendc.grouped_matmul_w4a8(x, self.weight, expert_idx, self.a_scale, self.weight_scale, self.num_experts)
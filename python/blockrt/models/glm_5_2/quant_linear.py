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

        # Weights stored as FP4 packed uint8 (1 byte = 2 FP4 elements).
        # `in_features` is the K dimension in BYTES (i.e. after dynamic_mx_quant
        # halves the element count: K_bytes = K_elements // 2).
        self.weight = nn.Parameter(
            torch.empty(out_features, int(in_features / 2), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        # Per-block scale (e8m0) — blocks run along the K (in_features) dimension,
        # NOT out_features.  n_blocks = K_bytes / block_size.
        n_blocks = (in_features + block_size - 1) // block_size
        self.weight_scale = nn.Parameter(
            torch.empty(out_features, int(n_blocks / 2), dtype=torch.float8_e4m3fn),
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
        x_2d = x#.reshape(-1, self.in_features)
        #print(f"MXFP8Linear{x_2d.shape=}", flush=True)

        # matmul_mxfp8: A 2D FP8, B 4D(nz) FP8 → FP32
        # B needs to be reshaped to N * nz format for the kernel
        # dequantScaleA=1.0 means A is already-scaled (scale baked into the value)
        # weight_scale is the per-block dequant scale for weights

        # For now, use a simpler path: cast → FP32 matmul fallback
        # until matmul_mxfp8 supports 2D * 2D directly
        # if x_2d.dtype == torch.float8_e4m3fn:
        #     x_bf16 = x_2d.to(torch.bfloat16)
        # else:
        #     x_bf16 = x_2d

        #w_bf16 = self.weight.to(torch.bfloat16)
        #print(f"MXFP8Linear{x_2d.shape=}", flush=True)
        #print(f"MXFP8Linear{self.weight.shape=}", flush=True)
        #out = torch.matmul(x_bf16, w_bf16.t())
        torch.ops.mk_ascendc.matmul_mxfp8(x_2d, self.weight)
        #print(f"MXFP8Linear{out.shape=}", flush=True)
        return out.reshape(*orig_shape[:-1], self.out_features)


class W4A8Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, blk_in: int = 16, blk_out: int = 16, is_gate_up = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.is_gate_up = is_gate_up

        # Weights stored as FP4 packed uint8 (1 byte = 2 FP4 elements).
        # `in_features` is the K dimension in BYTES (i.e. after dynamic_mx_quant
        # halves the element count: K_bytes = K_elements // 2).
        self.weight = nn.Parameter(
            torch.empty(int(in_features//blk_in), int(out_features//blk_out), blk_out, blk_in, dtype=torch.uint8),
            requires_grad=False,
        )
        # Per-block scale (e8m0) — blocks run along the K (in_features) dimension,
        # NOT out_features.  n_blocks = K_bytes / block_size.
        n_blocks = (in_features + blk_in - 1) // blk_in
        self.weight_scale = nn.Parameter(
            torch.empty(out_features * 2 if self.is_gate_up else out_features, int(n_blocks / 2) if self.is_gate_up else n_blocks, 2, dtype=torch.uint8),
            requires_grad=False,
        )
        n_blocks = (out_features + blk_out - 1) // blk_out
        self.x_scale = nn.Parameter(
            torch.empty(out_features, int(n_blocks / 2), 2, dtype=torch.uint8),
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

        out = torch.ops.mk_ascendc.matmul_w4a8(x, self.weight, self.x_scale, self.weight_scale)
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
        n_blocks = (actual_out + block_size - 1) // block_size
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
        block_in: int = 32,
        block_out: int = 16,
        is_gate_up: bool = False,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.in_features = in_features
        self.out_features = out_features
        self.block_in = block_in
        self.block_out = block_out
        self.is_gate_up = is_gate_up

        actual_out = out_features * 2 if is_gate_up else out_features
        self.weight = nn.Parameter(
            torch.empty([num_experts, (in_features // block_in) if is_gate_up else (in_features // block_in // 2), 
                out_features // block_out, block_out, block_in], dtype=torch.uint8),
            requires_grad=False,
        )
        # Scale blocks must cover the FULL (possibly fused) output dimension.
        # When is_gate_up=True the weight has actual_out = 2*out_features rows,
        # so n_blocks must use actual_out — otherwise the scale shape (e.g.
        # [E, 64]) won't match the concatenated gate+up scale (e.g. [E, 128]).
        n_blocks = (actual_out + block_out - 1) // block_out
        self.weight_scale = nn.Parameter(
            torch.empty([num_experts, actual_out , in_features // block_in // 2, 2], dtype=torch.uint8),
            requires_grad=False,
        )
        self.num_experts = num_experts
        self.a_scale = None
        self.expert_idx1 = None

    def forward(self, x: Tensor, expert_idx: Tensor) -> Tensor:
        """Forward with grouped_matmul, dequantizing weights on the fly.

        TODO: Replace with ``grouped_matmul_mxfp8`` once available.
        """
        if self.a_scale is None:
            self.a_scale = torch.ones([x.shape[0], int(x.shape[1] / self.block_in)], dtype=torch.uint8).npu()
        if self.expert_idx1 is None:
            self.expert_idx1 = torch.zeros_like(expert_idx).npu()
            bs = x.shape[0] / 8
            self.expert_idx1[0] = 0
            self.expert_idx1[1] = bs
            self.expert_idx1[2] = bs * 2
            self.expert_idx1[3] = bs * 3
            self.expert_idx1[4] = bs * 4
            self.expert_idx1[5] = bs * 5
            self.expert_idx1[6] = bs * 6
            self.expert_idx1[7] = bs * 7
            self.expert_idx1[8:] = bs * 8
        print(f"[grouped_matmul_w4a8]shape: {x.shape=} {self.weight.shape=} {self.a_scale.shape=} {self.weight_scale.shape=} {self.num_experts=}", flush=True)
        return torch.ops.mk_ascendc.grouped_matmul_w4a8(x, self.weight, self.expert_idx1, self.a_scale, self.weight_scale, self.num_experts)
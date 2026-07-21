"""AscendC-based dense SwiGLU MLP for Qwen3 models.

Forward flow::

    gate_up_proj matmul (gate + up fused) → swiglu → down_proj matmul → all_reduce (optional)

This mirrors the MoE gate_up_proj/down_proj pattern but for a single dense expert.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AscendCSwiGLUMLP(nn.Module):
    """Dense SwiGLU MLP using AscendC ops.

    Gate and up projections are fused into a single gate_up_proj matmul,
    matching the ``[dim, intermediate_size*2]`` weight layout used
    by grouped matmul in the MoE path.

    TP strategy:
    - gate_up_proj: column-parallel (split along intermediate dim)
    - down_proj: row-parallel (split along intermediate dim input)

    Args:
        dim: Model hidden dimension.
        intermediate_size: SwiGLU intermediate dimension (total).
        rank: Current device rank.
        world_size: TP world size.
        dtype: Data type. Defaults to ``torch.bfloat16``.
    """

    def __init__(
        self,
        dim: int,
        intermediate_size: int,
        rank: int = 0,
        world_size: int = 1,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        _dtype = dtype or torch.bfloat16
        self.dim = dim
        self.intermediate_size = intermediate_size
        self.rank = rank
        self.world_size = world_size

        _inter = intermediate_size // world_size

        # gate_up_proj: [dim, inter*2/ws] — gate + up fused, column-parallel
        self.gate_up_proj = nn.Parameter(torch.empty(dim, _inter * 2, dtype=_dtype))

        # down_proj: [inter/ws, dim] — row-parallel (input dim split)
        self.down_proj = nn.Parameter(torch.empty(_inter, dim, dtype=_dtype))

    @torch.no_grad()
    def init_parameters(self, hf_mlp, rank: int, world_size: int) -> None:
        """Load and TP-shard MLP weights from a HuggingFace ``mlp`` module.

        HF layout: gate_proj [dim, inter], up_proj [dim, inter],
        down_proj [inter, dim].
        """
        gate_w = hf_mlp.gate_proj.weight.detach()   # [dim, inter]
        up_w = hf_mlp.up_proj.weight.detach()       # [dim, inter]
        down_w = hf_mlp.down_proj.weight.detach()   # [inter, dim]

        if world_size > 1:
            from blockrt.dist.utils import shard_local
            # gate_up_proj splits along output dim (axis 1)
            gate_w = shard_local(gate_w, world_size, 1, rank)
            up_w = shard_local(up_w, world_size, 1, rank)
            # down_proj splits along input dim (axis 0)
            down_w = shard_local(down_w, world_size, 0, rank)

        # Fuse gate + up along output dim
        gate_up_proj = torch.cat([gate_w, up_w], dim=1)
        self.gate_up_proj.copy_(gate_up_proj)
        self.down_proj.copy_(down_w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: ``[..., dim]`` — input hidden states.

        Returns:
            ``[..., dim]`` — MLP output.
        """
        # gate_up_proj matmul: [..., dim] @ [dim, inter*2/ws] → [..., inter*2/ws]
        up_gate = torch.ops.mk_ascendc.matmul(x, self.gate_up_proj)

        # SwiGLU: splits inter*2 into gate/up, applies silu(gate) * up
        swiglu_out = torch.ops.mk_ascendc.swiglu(up_gate)

        # down_proj matmul: [..., inter/ws] @ [inter/ws, dim] → [..., dim]
        out = torch.ops.mk_ascendc.matmul(swiglu_out, self.down_proj)

        # TP all-reduce
        if self.world_size > 1:
            out = torch.ops.mk_ascendc.all_reduce_v2(out)

        return out

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, intermediate_size={self.intermediate_size}, "
            f"rank={self.rank}, world_size={self.world_size}"
        )

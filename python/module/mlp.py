"""Clean nn.Module wrappers for MLP variants."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .linear import (
    ColumnParallelLinear,
    LinearNoBias,
    RowParallelLinear,
)

class MLP(nn.Module):
    """Standard two-layer MLP with SiLU activation.

    ``forward(x)`` computes ``fc2(silu(fc1(x)))``, dispatching to
    ``torch.ops.mk_triton.matmul`` and ``torch.ops.mk_triton.silu``.

    Args:
        in_features: Number of input features.
        hidden_features: Number of hidden (intermediate) features.
        out_features: Number of output features.
        bias: Whether linear layers include bias terms.
        dtype: Data type. Defaults to ``torch.bfloat16``.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        bias: bool = False,
        dtype: torch.dtype | None = torch.bfloat16,
    ):
        super().__init__()
        if not bias:
            self.fc1 = LinearNoBias(in_features, hidden_features, dtype=dtype)
            self.fc2 = LinearNoBias(hidden_features, out_features, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.ops.mk_triton.silu(self.fc1(x)))


class TensorParallelMLP(nn.Module):
    """TP variant of the standard two-layer MLP.

    ``forward(x)`` computes ``fc2(silu(fc1(x)))`` with column-parallel
    ``fc1`` and row-parallel ``fc2``.

    Args:
        rank: Current device rank.
        world_size: TP world size.
        in_features: Number of input features.
        hidden_features: Number of hidden (intermediate) features.
        out_features: Number of output features.
        bias: Whether linear layers include bias terms.
        dtype: Data type. Defaults to ``torch.bfloat16``.
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        in_features: int,
        hidden_features: int,
        out_features: int,
        bias: bool = False,
        dtype: torch.dtype | None = torch.bfloat16,
    ):
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        self.fc1 = ColumnParallelLinear(
            rank, world_size, in_features, hidden_features, bias=bias, dtype=dtype
        )
        self.fc2 = RowParallelLinear(
            rank, world_size, hidden_features, out_features, bias=bias,
            reduce_output=True, dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.ops.mk_triton.silu(self.fc1(x)))


class SwiGLUMLP(nn.Module):
    """SwiGLU MLP with three linear projections.

    ``forward(x)`` computes ``down(silu(gate(x)) * up(x))``, dispatching to
    ``torch.ops.mk_triton.matmul`` and ``torch.ops.mk_triton.silu``.

    When ``fused=True``, gate and up matmuls are fused into one kernel.

    Args:
        dim: Model hidden dimension.
        intermediate_size: SwiGLU intermediate dimension.
        fused: Use ``fused_swiglu`` kernel instead of separate matmul + swiglu.
        bias: Whether linear layers include bias terms.
        dtype: Data type. Defaults to ``torch.bfloat16``.
    """

    def __init__(
        self,
        dim: int,
        intermediate_size: int,
        fused: bool = True,
        bias: bool = False,
        dtype: torch.dtype | None = torch.bfloat16,
    ):
        super().__init__()
        self.fused = fused
        self.gate_proj = LinearNoBias(dim, intermediate_size, dtype=dtype)
        self.up_proj = LinearNoBias(dim, intermediate_size, dtype=dtype)
        self.down_proj = LinearNoBias(intermediate_size, dim, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # if self.fused:
        #     return self.down_proj(
        #         torch.ops.mk_triton.fused_swiglu(x, self.gate_proj.weight, self.up_proj.weight)
        #     )
        return self.down_proj(
            torch.ops.mk_triton.silu_mul_up(self.gate_proj(x), self.up_proj(x))
        )


class TensorParallelSwiGLUMLP(nn.Module):
    """TP variant of the SwiGLU MLP.

    Gate and up projections are column-parallel (split output dim).
    Down projection is row-parallel (split input dim) with all-reduce.

    When ``fused=True``, gate and up matmuls are fused into one kernel.

    Args:
        rank: Current device rank.
        world_size: TP world size.
        dim: Model hidden dimension.
        intermediate_size: SwiGLU intermediate dimension.
        fused: Use ``fused_swiglu`` kernel instead of separate matmul + swiglu.
        bias: Whether linear layers include bias terms.
        dtype: Data type. Defaults to ``torch.bfloat16``.
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        dim: int,
        intermediate_size: int,
        fused: bool = True,
        bias: bool = False,
        dtype: torch.dtype | None = torch.bfloat16,
    ):
        super().__init__()
        self._fused = fused
        self.gate_proj = ColumnParallelLinear(
            rank, world_size, dim, intermediate_size, bias=bias, dtype=dtype
        )
        self.up_proj = ColumnParallelLinear(
            rank, world_size, dim, intermediate_size, bias=bias, dtype=dtype
        )
        self.down_proj = RowParallelLinear(
            rank, world_size, intermediate_size, dim, bias=bias, dtype=dtype,
        )

        self.rank = rank
        self.world_size = world_size

    @torch.no_grad()
    def init_parameters(
        self,
        mlp,
        rank: int,
        world_size: int,
    ) -> None:
        """Load and TP-shard MLP weights from a HF ``mlp`` module."""

        gate_w = mlp.gate_proj.weight.detach()
        up_w = mlp.up_proj.weight.detach()
        down_w = mlp.down_proj.weight.detach()
        
        if world_size > 1:
            from blockrt.dist.utils import shard_local
            gate_w = shard_local(gate_w, world_size, 0, rank)
            up_w = shard_local(up_w, world_size, 0, rank)
            down_w = shard_local(down_w, world_size, 1, rank)
            
        self.gate_proj.weight.copy_(gate_w)
        self.up_proj.weight.copy_(up_w)
        self.down_proj.weight.copy_(down_w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        x = torch.ops.mk_triton.silu_mul_up(gate, up)
        x = self.down_proj(x)
        if self.world_size > 1:
            x = torch.ops.mk_ascendc.allreduce(x)
        return x
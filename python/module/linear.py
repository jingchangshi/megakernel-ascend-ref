"""Clean nn.Module wrappers for linear transformations."""

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def _init_weight(tensor: torch.Tensor) -> torch.Tensor:
    """Kaiming uniform init, matching the project convention."""
    weight_fp32 = tensor.to(torch.float32)
    nn.init.kaiming_uniform_(weight_fp32)
    return nn.Parameter(weight_fp32.to(tensor.dtype))


class LinearNoBias(nn.Module):
    """Standard linear layer wrapping ``F.linear`` (dispatches to ``torch.ops.aten.linear``).

    Args:
        in_features: Number of input features.
        out_features: Number of output features.
        bias: Whether to include a bias term. Defaults to True.
        dtype: Data type. Defaults to ``torch.bfloat16``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        _dtype = dtype or torch.bfloat16
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=_dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.mk_ascendc.matmul(x, self.weight)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


class ColumnParallelLinear(nn.Module):
    """Linear layer with column parallelism (splits output features across devices).

    Each device holds a shard of the weight matrix and computes its portion
    of the output. No communication is needed in forward; callers are
    responsible for gathering outputs if needed.

    Args:
        in_features: Number of input features.
        out_features: Total number of output features (before splitting).
        bias: Whether to include a bias term. Defaults to True.
        dtype: Data type. Defaults to ``torch.bfloat16``.
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        in_features: int,
        out_features: int,
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if out_features % world_size != 0:
            raise ValueError(
                f"out_features ({out_features}) must be divisible by world_size ({world_size})"
            )

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.world_size = world_size
        self.part_out_features = out_features // world_size

        _dtype = dtype or torch.bfloat16
        self.weight = nn.Parameter(torch.empty(self.part_out_features, in_features, dtype=_dtype))

        if bias:
            self.bias = nn.Parameter(torch.zeros(self.part_out_features, dtype=_dtype))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.mk_triton.matmul(x, self.weight)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"part_out_features={self.part_out_features}, "
            f"world_size={self.world_size}, bias={self.bias is not None}"
        )


class RowParallelLinear(nn.Module):
    """Linear layer with row parallelism (splits input features across devices).

    Input ``x`` is assumed to already be sharded along its last dimension.
    Each device computes a partial sum; an all-reduce sums them to produce
    the full output. Bias (if present) is added after the all-reduce.

    Args:
        in_features: Total number of input features (before splitting).
        out_features: Number of output features.
        bias: Whether to include a bias term. Defaults to True.
        dtype: Data type. Defaults to ``torch.bfloat16``.
    """

    def __init__(
        self,
        rank: int,
        world_size: int, #TP world size
        in_features: int,
        out_features: int,
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if in_features % world_size != 0:
            raise ValueError(
                f"in_features ({in_features}) must be divisible by world_size ({world_size})"
            )

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.world_size = world_size
        self.part_in_features = in_features // world_size

        _dtype = dtype or torch.bfloat16
        self.weight = nn.Parameter(torch.empty(out_features, self.part_in_features, dtype=_dtype))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=_dtype))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor, out:  torch.Tensor|None = None) -> torch.Tensor:
        y = torch.ops.mk_triton.matmul(x, self.weight, out)
        return y

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"part_in_features={self.part_in_features}, "
            f"world_size={self.world_size}, "
            f"bias={self.bias is not None}"
        )
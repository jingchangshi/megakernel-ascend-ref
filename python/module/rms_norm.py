"""RMSNorm layer dispatching to ``torch.ops.mk_triton.rms_norm``."""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Args:
        dim: Normalized shape dimension.
        eps: Epsilon for numerical stability.
        dtype: Data type. Defaults to ``torch.bfloat16``.
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        _dtype = dtype or torch.bfloat16
        self.weight = nn.Parameter(torch.ones(dim, dtype=_dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        if residual is not None:
            x = torch.ops.mk_triton.add(x, residual)
        return torch.ops.mk_triton.rms_norm(x, self.weight, self.eps)

    def extra_repr(self) -> str:
        return f"dim={self.weight.shape[0]}, eps={self.eps}"

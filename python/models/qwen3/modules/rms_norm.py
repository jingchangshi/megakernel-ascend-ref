"""RMSNorm and Fused Add+RMSNorm layers dispatching to AscendC ops."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.mk_ascendc.rms_norm(x, self.weight, self.eps)

    def extra_repr(self) -> str:
        return f"dim={self.weight.shape[0]}, eps={self.eps}"


class AddRmsNorm(nn.Module):
    """Fused residual add + RMSNorm using ``torch.ops.mk_ascendc.add_rms_norm``.

    Mirrors the C++ ``ops::add_rms_norm``::

        y, residual, rstd = add_rms_norm(x1, x2, gamma)

    where ``y = rms_norm(x1 + x2, gamma)`` and ``residual = x1 + x2``.

    Args:
        dim: Normalized shape dimension.
        eps: Epsilon for numerical stability.
        dtype: Data type. Defaults to ``torch.bfloat16``.
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        _dtype = dtype or torch.bfloat16
        self.weight = nn.Parameter(torch.ones(dim, dtype=_dtype))
        self.eps = eps

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward: fused add + rms_norm.

        Returns:
            ``(y, residual, rstd)`` where y is the normalized output,
            residual is the element-wise sum (saved for subsequent layers),
            and rstd is the reciprocal standard deviation.
        """
        return torch.ops.mk_ascendc.add_rms_norm(x1, x2, self.weight, self.eps)

    def extra_repr(self) -> str:
        return f"dim={self.weight.shape[0]}, eps={self.eps}"

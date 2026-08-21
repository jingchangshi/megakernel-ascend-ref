import torch
import torch.nn as nn
class RMSNorm(nn.Module):
    def __init__(self,
                 hidden_size: int,
                 eps: float = 1e-6,
                 var_hidden_size: int | None = None,
                 dtype: torch.dtype | None = None,
                 with_bias: bool = False
                 )->None:
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        weight_dtype = dtype or torch.get_default_dtype()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=weight_dtype))
        self.with_bias = with_bias
        if with_bias:
            self.bias = torch.nn.Parameter(torch.zeros(hidden_size), requires_grad=False)
    
    def forward(
            self,
            x: torch.Tensor,
            residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual == None:
            y = torch.ops.mk_ascendc.rms_norm(x, self.weight, self.variance_epsilon)
            return y, x
        else:
            y, residual, __ = torch.ops.mk_ascendc.add_rms_norm(x, residual, self.weight, self.variance_epsilon)
            if self.with_bias:
                y = torch.ops.mk_ascendc.add(y, self.bias)
            return y, residual
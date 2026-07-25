import torch
import torch.nn as nn
class RMSNorm(nn.Module):
    def __init__(self,
                 hidden_size: int,
                 eps: float = 1e-6,
                 var_hidden_size: int | None = None,
                 dtype: torch.dtype | None = None,
                 )->None:
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        weight_dtype = dtype or torch.get_default_dtype()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=weight_dtype))

    def forward(
            self,
            x: torch.Tensor,
            residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual == None:
            print("input_layernorm rms_norm weight ", self.weight, flush=True)
            x = torch.ops.mk_ascendc.rms_norm(x, self.weight, self.variance_epsilon)
            return x, x
        else:
            print("input_layernorm add_rms_norm", flush=True)
            x, residual, __ = torch.ops.mk_ascendc.add_rms_norm(x, residual, self.weight, self.variance_epsilon)
            return x, residual
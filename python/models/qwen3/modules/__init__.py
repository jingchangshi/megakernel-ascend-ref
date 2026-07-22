"""AscendC-based nn.Module wrappers for Qwen3 model."""

from .attention import AscendCAttention
from .mlp import AscendCSwiGLUMLP
from .rms_norm import AddRmsNorm, RMSNorm

__all__ = [
    "AscendCAttention",
    "AscendCSwiGLUMLP",
    "AddRmsNorm",
    "RMSNorm",
]

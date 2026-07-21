"""AscendC-based nn.Module wrappers for Qwen3 MoE model."""

from .attention import AscendCAttention
from .moe import Qwen3MoeBlock
from .rms_norm import AddRmsNorm, RMSNorm

__all__ = [
    "AscendCAttention",
    "Qwen3MoeBlock",
    "AddRmsNorm",
    "RMSNorm",
]

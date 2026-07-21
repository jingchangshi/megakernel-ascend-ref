"""Qwen3 model configuration with preset sizes."""

from __future__ import annotations

from dataclasses import dataclass, field

from blockrt.models.model_args import BaseModelArgs

__all__ = ["Qwen3ModelArgs"]


@dataclass
class Qwen3ModelArgs(BaseModelArgs):
    """Configuration for Qwen3 models.

    Field defaults correspond to the 0.6B variant. Use classmethod
    presets (e.g. ``Qwen3ModelArgs.qwen3_8b()``) to get configs for
    other sizes.
    """

    arch_name: str = "qwen3"

    dim: int = 1024
    n_layers: int = 28
    n_heads: int = 16
    n_kv_heads: int = 8
    intermediate_size: int = 3072
    vocab_size: int = 151936
    max_seq_len: int = 32768
    max_position_embeddings: int = 32768

    rope_theta: float = 1000000.0
    eps: float = 1e-6

    use_sliding_window: bool = False
    sliding_window: int | None = None

    max_batch_size: int = 1
    dtype: str = "bf16"

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @classmethod
    def qwen3_0_6b(cls) -> Qwen3ModelArgs:
        return cls(
            dim=1024,
            n_layers=28,
            n_heads=16,
            n_kv_heads=8,
            intermediate_size=3072,
        )

    @classmethod
    def qwen3_1_7b(cls) -> Qwen3ModelArgs:
        return cls(
            dim=2048,
            n_layers=28,
            n_heads=16,
            n_kv_heads=8,
            intermediate_size=5504,
        )

    @classmethod
    def qwen3_4b(cls) -> Qwen3ModelArgs:
        return cls(
            dim=2560,
            n_layers=36,
            n_heads=32,
            n_kv_heads=8,
            intermediate_size=9728,
        )

    @classmethod
    def qwen3_8b(cls) -> Qwen3ModelArgs:
        return cls(
            dim=4096,
            n_layers=36,
            n_heads=32,
            n_kv_heads=8,
            intermediate_size=12288,
        )

    @classmethod
    def qwen3_14b(cls) -> Qwen3ModelArgs:
        return cls(
            dim=5120,
            n_layers=40,
            n_heads=40,
            n_kv_heads=8,
            intermediate_size=13824,
        )

    @classmethod
    def qwen3_32b(cls) -> Qwen3ModelArgs:
        return cls(
            dim=5120,
            n_layers=64,
            n_heads=40,
            n_kv_heads=8,
            intermediate_size=25600,
        )

    @classmethod
    def qwen3_72b(cls) -> Qwen3ModelArgs:
        return cls(
            dim=8192,
            n_layers=80,
            n_heads=64,
            n_kv_heads=8,
            intermediate_size=29568,
        )

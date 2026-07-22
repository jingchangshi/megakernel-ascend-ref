"""Qwen3 MoE model configuration with preset sizes."""

from __future__ import annotations

from dataclasses import dataclass, field

from blockrt.models.model_args import BaseModelArgs

__all__ = ["Qwen3MoeModelArgs"]


@dataclass
class Qwen3MoeModelArgs(BaseModelArgs):
    """Configuration for Qwen3 MoE models.

    Field defaults correspond to the Qwen3-2.5B-MoE variant. Use classmethod
    presets (e.g. ``Qwen3MoeModelArgs.qwen3_moe_a2_7b()``) for other sizes.
    """

    arch_name: str = "qwen3_moe"

    dim: int = 1024
    n_layers: int = 28
    n_heads: int = 16
    n_kv_heads: int = 8
    intermediate_size: int = 1536

    # MoE-specific
    n_experts: int = 64
    top_k: int = 8
    moe_intermediate_size: int = 512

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

    # ── Presets ─────────────────────────────────────────────────────────────

    @classmethod
    def qwen3_moe_2_5b(cls) -> Qwen3MoeModelArgs:
        """Qwen3-2.5B-MoE: 2.5B total params, ~1.5B active."""
        return cls(
            dim=1024,
            n_layers=28,
            n_heads=16,
            n_kv_heads=8,
            intermediate_size=1536,
            n_experts=64,
            top_k=8,
            moe_intermediate_size=512,
        )

    @classmethod
    def qwen3_moe_a2_7b(cls) -> Qwen3MoeModelArgs:
        """Qwen3-2.5B-MoE-A2.7B (training-stage variant)."""
        return cls(
            dim=1024,
            n_layers=28,
            n_heads=16,
            n_kv_heads=8,
            intermediate_size=1536,
            n_experts=64,
            top_k=8,
            moe_intermediate_size=512,
        )

    @classmethod
    def qwen3_moe_30b_a3b(cls) -> Qwen3MoeModelArgs:
        """Qwen3-30B-A3B: 30B total params, ~3B active.

        Confirmed config::

            hidden_size=2048, n_layers=48, n_heads=32, n_kv_heads=4,
            intermediate_size=6144, n_experts=128, top_k=8,
            moe_intermediate_size=768, max_position_embeddings=40960
        """
        return cls(
            dim=2048,
            n_layers=48,
            n_heads=32,
            n_kv_heads=4,
            intermediate_size=6144,
            n_experts=128,
            top_k=8,
            moe_intermediate_size=768,
            max_position_embeddings=40960,
        )

    @classmethod
    def qwen3_moe_15b(cls) -> Qwen3MoeModelArgs:
        """Qwen3-15B-MoE: 15B total params, ~3B active."""
        return cls(
            dim=2048,
            n_layers=28,
            n_heads=16,
            n_kv_heads=8,
            intermediate_size=5504,
            n_experts=128,
            top_k=8,
            moe_intermediate_size=1408,
        )

    @classmethod
    def qwen3_moe_a14b(cls) -> Qwen3MoeModelArgs:
        """Qwen3-15B-MoE-A14B (training-stage variant)."""
        return cls(
            dim=2048,
            n_layers=28,
            n_heads=16,
            n_kv_heads=8,
            intermediate_size=5504,
            n_experts=128,
            top_k=8,
            moe_intermediate_size=1408,
        )

    @classmethod
    def qwen3_moe_57b(cls) -> Qwen3MoeModelArgs:
        """Qwen3-57B-MoE: 57B total params, ~13B active."""
        return cls(
            dim=4096,
            n_layers=28,
            n_heads=32,
            n_kv_heads=8,
            intermediate_size=8448,
            n_experts=256,
            top_k=8,
            moe_intermediate_size=1408,
        )

    @classmethod
    def qwen3_moe_a14b_v2(cls) -> Qwen3MoeModelArgs:
        """Qwen3-MoE-A14B-v2 (training-stage variant)."""
        return cls(
            dim=2048,
            n_layers=28,
            n_heads=16,
            n_kv_heads=8,
            intermediate_size=5504,
            n_experts=128,
            top_k=8,
            moe_intermediate_size=1408,
        )

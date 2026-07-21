"""Embedding layers dispatching to ``torch.ops.mk_ascendc.embedding``."""

import math

import torch
import torch.nn as nn


class Embedding(nn.Module):
    """Token embedding layer.

    Args:
        vocab_size: Vocabulary size.
        dim: Embedding dimension.
        dtype: Data type. Defaults to ``torch.bfloat16``.
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        _dtype = dtype or torch.bfloat16
        self.vocab_size = vocab_size
        self.dim = dim
        self.weight = nn.Parameter(torch.empty(vocab_size, dim, dtype=_dtype))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(self.dim))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.ops.mk_ascendc.embedding(input_ids, self.weight)

    def extra_repr(self) -> str:
        return f"vocab_size={self.vocab_size}, dim={self.dim}"


class ParallelEmbedding(nn.Module):
    """Vocabulary-parallel embedding layer.

    Splits the vocabulary across devices. Each rank holds a shard of
    the embedding matrix. Out-of-range token IDs are masked to zero
    and an all-reduce sums the partial embeddings.

    Args:
        vocab_size: Total vocabulary size.
        dim: Embedding dimension.
        rank: Current device rank.
        world_size: Total TP world size.
        dtype: Data type. Defaults to ``torch.bfloat16``.
    """

    def __init__(
        self,
        vocab_size: int,
        dim: int,
        rank: int,
        world_size: int,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if vocab_size % world_size != 0:
            raise ValueError(
                f"vocab_size ({vocab_size}) must be divisible by world_size ({world_size})"
            )

        _dtype = dtype or torch.bfloat16
        self.vocab_size = vocab_size
        self.dim = dim
        self.rank = rank
        self.world_size = world_size
        self.part_vocab_size = vocab_size // world_size
        self.vocab_start_idx = rank * self.part_vocab_size
        self.vocab_end_idx = self.vocab_start_idx + self.part_vocab_size

        self.weight = nn.Parameter(
            torch.empty(self.part_vocab_size, dim, dtype=_dtype)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(self.dim))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        local_ids = input_ids - self.vocab_start_idx
        mask = (local_ids < 0) | (local_ids >= self.part_vocab_size)
        local_ids[mask] = 0

        y = torch.ops.mk_ascendc.embedding(local_ids, self.weight)
        y[mask] = 0.0

        y = torch.ops.mk_ascendc.all_reduce(y)
        return y

    def extra_repr(self) -> str:
        return (
            f"vocab_size={self.vocab_size}, dim={self.dim}, "
            f"part_vocab_size={self.part_vocab_size}, world_size={self.world_size}"
        )

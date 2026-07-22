"""Attention layers with fused QKV projection, Q/K RMSNorm, and PagedKVCache.

Forward flow::

    Fused QKV projection → Q/K RMSNorm + RoPE + KV write → Paged GQA → O projection
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..models.paged_kv_cache import PagedKVCache


class TensorParallelAttention(nn.Module):
    """TP variant of fused-QKV attention.

    QKV projection is column-parallel (split over ``total_heads`` dim).
    Output projection is row-parallel (all-reduce afterwards).

    Args:
        dim: Model hidden dimension.
        n_heads: Number of query heads (total across devices).
        n_kv_heads: Number of key/value heads (total across devices).
        head_dim: Dimension per head.
        layer_id: Layer index (for KV cache look-up).
        rank: Current device rank.
        world_size: TP world size.
        dtype: Data type. Defaults to ``torch.bfloat16``.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        layer_id: int,
        rank: int=0,
        world_size: int=1,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
        fused: bool = True
    ):
        super().__init__()
        if n_heads % n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
            )
        if n_heads % world_size != 0:
            raise ValueError(
                f"n_heads ({n_heads}) must be divisible by world_size ({world_size})"
            )
        if n_kv_heads % world_size != 0:
            raise ValueError(
                f"n_kv_heads ({n_kv_heads}) must be divisible by world_size ({world_size})"
            )

        _dtype = dtype or torch.bfloat16
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_local_heads = n_heads // world_size
        self.n_local_kv_heads = n_kv_heads // world_size
        self.n_rep = n_heads // n_kv_heads
        self.layer_id = layer_id
        self.rank = rank
        self.world_size = world_size

        # Fused QKV: per-rank shard of [Q | K | V]
        qkv_out_total = (n_heads + 2 * n_kv_heads) * head_dim
        self.wqkv = nn.Parameter(torch.empty(qkv_out_total // world_size, dim, dtype=_dtype))

        # Output projection: row-parallel
        q_out_total = n_heads * head_dim
        self.wo = nn.Parameter(torch.empty(dim, q_out_total // world_size, dtype=_dtype))
        # Q/K RMSNorm (per-rank, shared across heads)
        self.q_norm_weight = nn.Parameter(torch.ones(head_dim, dtype=_dtype))
        self.k_norm_weight = nn.Parameter(torch.ones(head_dim, dtype=_dtype))
        self.eps = eps
        self.sm_scale = head_dim ** -0.5
        self.soft_cap = 0.0

    @torch.no_grad()
    def init_parameters(
        self,
        self_attn,
        rank: int,
        world_size: int,
    ) -> None:
        """Load and TP-shard attention weights from a HF ``self_attn`` module."""
        self.rank = rank
        self.world_size = world_size
        wq = self_attn.q_proj.weight.detach()
        wk = self_attn.k_proj.weight.detach()
        wv = self_attn.v_proj.weight.detach()
        wo = self_attn.o_proj.weight.detach()

        if world_size > 1:
            from blockrt.dist.utils import shard_local
            wq = shard_local(wq, world_size, 0, rank)
            wk = shard_local(wk, world_size, 0, rank)
            wv = shard_local(wv, world_size, 0, rank)
            wo = shard_local(wo, world_size, 1, rank)

        self.wqkv.copy_(torch.cat((wq, wk, wv), dim=0))
        self.wo.copy_(wo)

        if hasattr(self_attn, "q_norm"):
            self.q_norm_weight.copy_(self_attn.q_norm.weight.detach())
        if hasattr(self_attn, "k_norm"):
            self.k_norm_weight.copy_(self_attn.k_norm.weight.detach())

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: PagedKVCache,
    ) -> torch.Tensor:
        """Forward pass (tensor-parallel).

        Args:
            x: ``[batch, seq_len, dim]`` — replicated input.
            cos: RoPE cos cache ``[seq_len, head_dim]``.
            sin: RoPE sin cache ``[seq_len, head_dim]``.
            kv_cache: Paged KV cache.
            attn_mask: Unused.

        Returns:
            ``[batch, seq_len, dim]`` — replicated output (after all-reduce).
        """
        # ── Fused QKV projection (column-parallel) ────────────────────────
        B, S, H = x.shape
        qkv_out = torch.ops.mk_triton.matmul(x, self.wqkv)
        # ── Q/K RMSNorm + RoPE + write KV to paged cache ──────────────────
        key_cache, value_cache, block_tables, kv_lens = kv_cache.get_layer_kv_cache(
            self.layer_id
        )
        qkv_out = qkv_out.view(B, S, -1, self.head_dim)
        q_norm_rope = torch.ops.mk_triton.qk_norm_rope_update_kvcache(
            qkv_out,
            key_cache,
            value_cache,
            block_tables,
            kv_lens,
            self.q_norm_weight,
            self.k_norm_weight,
            cos,
            sin,
            self.eps,
        )  # [B, S, n_local_heads, head_dim]
        q_norm_rope = q_norm_rope.view(B, S, -1, self.head_dim)
        # ── Paged GQA (per-rank) ───────────────────────────────────────
        attn_out = torch.ops.mk_triton.paged_gqa(
            q_norm_rope,
            key_cache,
            value_cache,
            block_tables,
            kv_lens,
            self.sm_scale,
            self.soft_cap,
        )  # [B, S, n_local_heads, head_dim]
        attn_out = attn_out.view(B, S, -1)
        # ── Output projection (row-parallel + all-reduce) ──────────────────
        o_out = torch.ops.mk_triton.matmul(attn_out, self.wo)
        if self.world_size > 1:
            o_out = torch.ops.mk_ascendc.allreduce(o_out)

        return o_out
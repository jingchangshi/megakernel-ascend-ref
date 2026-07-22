"""AscendC-based self-attention with separate QKV projections, per-head Q/K norm, RoPE, and paged flash attention.

Mirrors the C++ ``buildSelfAttention`` pipeline::

    Q matmul + K matmul + V matmul → Q per-head RMSNorm + K per-head RMSNorm
    → RoPE → view_and_cache_nd (KV cache write)
    → tiled_fai (paged flash attention)
    → O projection matmul → all_reduce (optional)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AscendCAttention(nn.Module):
    """Self-attention using AscendC ops, with separate Q/K/V projections.

    No fused QKV slicing — each projection is an independent matmul,
    matching the HF ``q_proj`` / ``k_proj`` / ``v_proj`` layout.

    Heads are split across TP devices internally (column-parallel Q/K/V,
    row-parallel O).

    Args:
        dim: Model hidden dimension.
        n_heads: Total number of query heads (before TP split).
        n_kv_heads: Total number of key/value heads (before TP split).
        head_dim: Dimension per head.
        eps: Epsilon for Q/K RMSNorm.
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
        eps: float = 1e-5,
        rank: int = 0,
        world_size: int = 1,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        _dtype = dtype or torch.bfloat16
        self.dim = dim
        self.n_heads = n_heads // world_size
        self.n_kv_heads = n_kv_heads // world_size
        self.head_dim = head_dim
        self.q_size = self.n_heads * head_dim
        self.kv_size = self.n_kv_heads * head_dim
        self.eps = eps
        self.rank = rank
        self.world_size = world_size

        # Column-parallel Q/K/V (split heads)
        self.wq = nn.Parameter(torch.empty(self.q_size, dim, dtype=_dtype))
        self.wk = nn.Parameter(torch.empty(self.kv_size, dim, dtype=_dtype))
        self.wv = nn.Parameter(torch.empty(self.kv_size, dim, dtype=_dtype))

        # Row-parallel O projection
        self.wo = nn.Parameter(torch.empty(dim, self.q_size, dtype=_dtype))

        # Per-head Q/K RMSNorm weight (shared across heads)
        self.q_norm_weight = nn.Parameter(torch.ones(head_dim, dtype=_dtype))
        self.k_norm_weight = nn.Parameter(torch.ones(head_dim, dtype=_dtype))

    @torch.no_grad()
    def init_parameters(self, hf_attn, rank: int, world_size: int) -> None:
        """Load and TP-shard attention weights from a HuggingFace ``self_attn`` module."""
        wq = hf_attn.q_proj.weight.detach()
        wk = hf_attn.k_proj.weight.detach()
        wv = hf_attn.v_proj.weight.detach()
        wo = hf_attn.o_proj.weight.detach()

        if world_size > 1:
            from blockrt.dist.utils import shard_local
            wq = shard_local(wq, world_size, 0, rank)
            wk = shard_local(wk, world_size, 0, rank)
            wv = shard_local(wv, world_size, 0, rank)
            wo = shard_local(wo, world_size, 1, rank)

        self.wq.copy_(wq)
        self.wk.copy_(wk)
        self.wv.copy_(wv)
        self.wo.copy_(wo)

        if hasattr(hf_attn, "q_norm"):
            self.q_norm_weight.copy_(hf_attn.q_norm.weight.detach())
        if hasattr(hf_attn, "k_norm"):
            self.k_norm_weight.copy_(hf_attn.k_norm.weight.detach())

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_tables: torch.Tensor,
        q_seqlen: torch.Tensor,
        kv_seqlen: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass using decomposed AscendC ops (no QKV slicing).

        Args:
            x: ``[batch, seq_len, dim]`` — input hidden states.
            position_ids: ``[batch * seq_len]`` — position indices for RoPE.
            cos_sin_cache: ``[max_position_embeddings, head_dim]`` — precomputed.
            k_cache: ``[num_slots, kv_size]`` — KV cache key buffer (in/out).
            v_cache: ``[num_slots, kv_size]`` — KV cache value buffer (in/out).
            slot_mapping: ``[batch * seq_len]`` — paged cache slot indices.
            block_tables: ``[num_blocks]`` — paged block indirection table.
            q_seqlen: ``[batch]`` — query sequence lengths.
            kv_seqlen: ``[batch]`` — KV sequence lengths (after append).
            mask: Optional attention mask.

        Returns:
            ``[batch, seq_len, dim]`` — attention output.
        """
        B, S, _ = x.shape

        # ── 1. Separate Q/K/V projections (no slicing) ─────────────────────
        q = torch.ops.mk_ascendc.matmul(x, self.wq)  # [B, S, q_size]
        k = torch.ops.mk_ascendc.matmul(x, self.wk)  # [B, S, kv_size]
        v = torch.ops.mk_ascendc.matmul(x, self.wv)  # [B, S, kv_size]
        v = v.view(B * S, self.n_kv_heads, self.head_dim)  # [B*S, n_kv_heads, head_dim]

        # ── 2. Per-head Q RMSNorm ────────────────────────────────────────
        q = q.view(B * S * self.n_heads, self.head_dim)
        q_normed = torch.ops.mk_ascendc.rms_norm(q, self.q_norm_weight, self.eps)
        q_normed = q_normed.view(B * S, self.n_heads, self.head_dim)

        # ── 3. Per-head K RMSNorm ────────────────────────────────────────
        k = k.view(B * S * self.n_kv_heads, self.head_dim)
        k_normed = torch.ops.mk_ascendc.rms_norm(k, self.k_norm_weight, self.eps)
        k_normed = k_normed.view(B * S, self.n_kv_heads, self.head_dim)

        # ── 4. RoPE ──────────────────────────────────────────────────────
        q_rope, k_rope = torch.ops.mk_ascendc.rope(
            position_ids, q_normed, k_normed, cos_sin_cache,
        )

        # ── 5. KV cache write (v is already separate, no slicing) ─────────
        k_cache, v_cache = torch.ops.mk_ascendc.reshape_and_cache_nd(
            k_rope, v, k_cache, v_cache, slot_mapping,
            self.n_kv_heads, self.head_dim,
        )

        # ── 6. Paged flash attention ─────────────────────────────────────
        # FAI expects 4-D paged layout [num_blocks, block_size, n_kv_heads, head_dim]
        attn_out = torch.ops.mk_ascendc.fai(
            q_rope, k_cache, v_cache,
            block_tables, q_seqlen, kv_seqlen, mask,
        )

        # ── 7. O projection ──────────────────────────────────────────────
        # FAI output is [B*S, n_heads, head_dim], flatten to [B*S, q_size]
        # for the row-parallel matmul (wo: [dim, q_size]) → [B*S, dim]
        o_out = torch.ops.mk_ascendc.matmul(
            attn_out.view(B * S, self.q_size), self.wo)
        o_out = o_out.view(B, S, self.dim)  # restore 3-D for downstream norm

        # ── 8. TP all-reduce ──────────────────────────────────────────────
        if self.world_size > 1:
            o_out = torch.ops.mk_ascendc.all_reduce_v2(o_out, self.rank, self.world_size)

        return o_out

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, n_heads={self.n_heads}, "
            f"n_kv_heads={self.n_kv_heads}, head_dim={self.head_dim}"
        )

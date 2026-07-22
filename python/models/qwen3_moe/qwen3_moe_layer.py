"""Qwen3 MoE decoder layer using AscendC ops.

Mirrors the C++ ``buildDecoderLayer`` / ``buildSelfAttention`` pipeline::

    Pre-norm (RMSNorm | AddRmsNorm)
    → AscendCAttention (QKV → Q/K Norm → RoPE → KV Cache → FAI → O proj + all-reduce)
    → Post-attention AddRmsNorm (fused residual + RMSNorm)
    → Qwen3MoeBlock (gate → topk → routing → grouped matmuls → finalize + all-reduce)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .modules.attention import AscendCAttention
from .modules.moe import Qwen3MoeBlock
from .modules.rms_norm import AddRmsNorm, RMSNorm
from ..paged_kv_cache import PagedKVCache

from .model_args import Qwen3MoeModelArgs


class Qwen3MoeLayer(nn.Module):
    """Single Qwen3 MoE decoder layer using AscendC ops.

    The first layer uses plain ``RMSNorm`` for pre-norm; all subsequent
    layers use ``AddRmsNorm`` which fuses residual accumulation into the
    normalization step (matching the C++ ``layerResidual_`` pattern).

    Args:
        args: Qwen3 MoE model configuration.
        layer_idx: Layer index (0-based).
        rank: Current device rank in TP.
        world_size: TP world size.
    """

    def __init__(
        self,
        args: Qwen3MoeModelArgs,
        layer_idx: int,
        rank: int = 0,
        world_size: int = 1,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        _dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

        # Input layer norm: layer 0 uses plain RMSNorm, others use fused AddRmsNorm
        if layer_idx == 0:
            self.input_norm = RMSNorm(args.dim, eps=args.eps, dtype=_dtype)
        else:
            self.input_norm = AddRmsNorm(args.dim, eps=args.eps, dtype=_dtype)

        # Self-attention (AscendC ops, TP split handled internally)
        self.attn = AscendCAttention(
            dim=args.dim,
            n_heads=args.n_heads,
            n_kv_heads=args.n_kv_heads,
            head_dim=args.head_dim,
            eps=args.eps,
            rank=rank,
            world_size=world_size,
            dtype=_dtype,
        )

        # Post-attention norm (fused add + rms_norm)
        self.post_attn_norm = AddRmsNorm(args.dim, eps=args.eps, dtype=_dtype)

        # MoE sparse expert block
        self.moe = Qwen3MoeBlock(
            dim=args.dim,
            n_experts=args.n_experts,
            top_k=args.top_k,
            expert_weight_dim=args.moe_intermediate_size,
            rank=rank,
            world_size=world_size,
            dtype=_dtype,
        )

    @torch.no_grad()
    def init_parameters(
        self,
        hf_layer,
        rank: int,
        world_size: int,
    ) -> None:
        """Load and TP-shard weights from a HuggingFace decoder layer."""
        self.attn.init_parameters(hf_layer.self_attn, rank, world_size)
        self.moe.init_parameters(hf_layer.mlp, rank, world_size)
        self.input_norm.weight.copy_(hf_layer.input_layernorm.weight.detach())
        self.post_attn_norm.weight.copy_(
            hf_layer.post_attention_layernorm.weight.detach())

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        position_ids: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        kv_cache: PagedKVCache,
        slot_mapping: torch.Tensor,
        q_seqlen: torch.Tensor,
        kv_seqlen: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of a single MoE decoder layer.

        Args:
            x: ``[batch, seq_len, dim]`` — input hidden states.
            residual: Accumulated residual from previous layers (``None``
                for layer 0).
            position_ids: ``[batch * seq_len]`` — position indices for RoPE.
            cos_sin_cache: ``[max_position_embeddings, head_dim]`` combined.
            kv_cache: PagedKVCache instance for cache management.
            slot_mapping: ``[batch * seq_len]`` — per-token cache slot index.
            q_seqlen: ``[batch]`` — query lengths.
            kv_seqlen: ``[batch]`` — KV lengths (after appending current).
            mask: Optional attention mask.

        Returns:
            ``(output, residual)`` — layer output and updated residual.
        """
        # ── Pre-norm ─────────────────────────────────────────────────────
        if self.layer_idx == 0:
            normed = self.input_norm(x)
        else:
            normed, _, new_residual = self.input_norm(x, residual)
            residual = new_residual  # x + previous residual

        # ── Self-attention (AscendC ops) ──────────────────────────────────
        # Flatten KV cache: [num_blocks, PAGE_SIZE, kv_heads, head_dim]
        # → [num_slots, kv_dim]
        layer_k, layer_v, layer_block_table, _ = kv_cache.get_layer_kv_cache(
            self.layer_idx)
        kv_dim = self.attn.n_kv_heads * self.attn.head_dim
        k_cache_flat = layer_k.view(-1, kv_dim)
        v_cache_flat = layer_v.view(-1, kv_dim)

        attn_out = self.attn(
            normed, position_ids, cos_sin_cache,
            k_cache_flat, v_cache_flat,
            slot_mapping, layer_block_table,
            q_seqlen, kv_seqlen, mask,
        )

        # ── Post-attention norm (fused add + rms_norm) ───────────────────
        mlp_input, _, post_residual = self.post_attn_norm(attn_out, x)

        # ── MoE MLP ──────────────────────────────────────────────────────
        # MoE expects 2-D [num_tokens, dim]; attn output is [B, S, dim]
        B, S, D = mlp_input.shape
        output = self.moe(mlp_input.view(B * S, D), post_residual.view(B * S, D))
        output = output.view(B, S, D)
        post_residual = post_residual.view(B, S, D)

        return output, post_residual

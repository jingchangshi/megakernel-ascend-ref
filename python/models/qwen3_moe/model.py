"""Qwen3 MoE top-level model using AscendC ops."""

from __future__ import annotations

import torch
import torch.nn as nn

from transformers import AutoModelForCausalLM, AutoConfig

from blockrt.module.rotary import prepare_cos_sin_cache
from .modules.rms_norm import AddRmsNorm
from ..paged_kv_cache import PagedKVCache

from .model_args import Qwen3MoeModelArgs
from .qwen3_moe_layer import Qwen3MoeLayer


class Qwen3MoeModel(nn.Module):
    """Qwen3 MoE causal language model using AscendC ops.

    Full pipeline::

        Embedding (torch.ops.mk_ascendc.embedding)
        → N × Qwen3MoeLayer (pre-norm → attn → post-norm → MoE)
        → Final AddRmsNorm + LM Head (+ optional all-gather for TP)

    Uses :class:`PagedKVCache` internally for KV cache management.

    Args:
        args: Qwen3 MoE model configuration.
        rank: Current device rank in TP. Defaults to 0.
        world_size: TP world size. Defaults to 1.
    """

    def __init__(
        self,
        args: Qwen3MoeModelArgs,
        rank: int = 0,
        world_size: int = 1,
    ):
        super().__init__()
        self.args = args
        self.rank = rank
        self.world_size = world_size
        head_dim = args.head_dim

        _dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
        device = torch.npu.current_device()

        # ── Embedding ────────────────────────────────────────────────────
        self.embed_tokens = nn.Parameter(
            torch.empty(args.vocab_size, args.dim, dtype=_dtype),
        )
        if world_size > 1:
            assert args.vocab_size % world_size == 0, \
                f"vocab_size ({args.vocab_size}) must be divisible by world_size ({world_size})"
            shard_size = args.vocab_size // world_size
            self.lm_head = self.embed_tokens[shard_size * rank : shard_size * (rank + 1), :]
            assert self.lm_head.is_contiguous()
        else:
            self.lm_head = self.embed_tokens
        # ── Decoder layers ───────────────────────────────────────────────
        self.layers = nn.ModuleList([
            Qwen3MoeLayer(args, layer_idx=i, rank=rank, world_size=world_size)
            for i in range(1)
        ])

        # ── Final norm ───────────────────────────────────────────────────
        self.final_norm = AddRmsNorm(args.dim, eps=args.eps, dtype=_dtype)

        # ── RoPE cache (combined cos_sin for AscendC rope op) ────────────
        cos, sin = prepare_cos_sin_cache(
            head_dim, args.max_position_embeddings, args.rope_theta,
        )
        # Build interleaved cos_sin cache: [max_pos, head_dim]
        # Format: [cos(θ₀), sin(θ₀), cos(θ₁), sin(θ₁), ...]
        half = head_dim // 2
        cos_sin = torch.empty(
            args.max_position_embeddings, head_dim,
            dtype=_dtype, device=device,
        )
        cos_sin[:, 0::2] = cos[:, :half].to(dtype=_dtype)
        cos_sin[:, 1::2] = sin[:, :half].to(dtype=_dtype)
        self.register_buffer("cos_sin_cache", cos_sin, persistent=False)

        # ── Paged KV cache ───────────────────────────────────────────────
        kv_heads = args.n_kv_heads // world_size if world_size > 1 else args.n_kv_heads
        self.kv_cache = PagedKVCache(
            PAGE_SIZE=128,
            num_layers=args.n_layers,
            batch_size=args.max_batch_size,
            max_length=args.max_seq_len,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            dtype=_dtype,
        )

    # ── Pretrained weight loading ─────────────────────────────────────────

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        rank: int = 0,
        world_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        load_weight: bool = True,
    ):
        """Build a ``Qwen3MoeModel`` and optionally load pretrained weights.

        Infers model size from HuggingFace config, builds matching args,
        instantiates, then copies + shards weights.

        Args:
            load_weight: If False, skip weight loading (faster for debugging).
        """
        hf_config = AutoConfig.from_pretrained(pretrained_model_name_or_path)

        # ── Read MoE-specific fields ─────────────────────────────────
        moe_config = hf_config.moe_config if hasattr(hf_config, "moe_config") else {}
        num_experts = moe_config.get("num_experts", 64)
        top_k = moe_config.get("top_k", 8)
        intermediate_size = hf_config.intermediate_size
        moe_intermediate_size = moe_config.get("intermediate_size", intermediate_size)

        args = Qwen3MoeModelArgs(
            dim=hf_config.hidden_size,
            n_layers=hf_config.num_hidden_layers,
            n_heads=hf_config.num_attention_heads,
            n_kv_heads=hf_config.num_key_value_heads,
            intermediate_size=intermediate_size,
            n_experts=num_experts,
            top_k=top_k,
            moe_intermediate_size=moe_intermediate_size,
            vocab_size=hf_config.vocab_size,
            max_position_embeddings=hf_config.max_position_embeddings,
            rope_theta=hf_config.rope_parameters['rope_theta'],
            eps=hf_config.rms_norm_eps,
            max_batch_size=1,
            dtype="bf16" if dtype == torch.bfloat16 else "fp16",
        )
        model = cls(args=args, rank=rank, world_size=world_size)
        if load_weight:
            model.init_parameters(pretrained_model_name_or_path, dtype)
        return model

    @torch.no_grad()
    def init_parameters(
        self,
        pretrained_model_name_or_path: str,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """Load HF Qwen3 MoE weights into this model, TP-sharding in-place."""
        hf_model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path, torch_dtype=dtype,
        )
        rank = self.rank
        world_size = self.world_size

        # Embedding
        self.embed_tokens.copy_(hf_model.model.embed_tokens.weight.detach())

        # Final norm
        self.final_norm.weight.copy_(hf_model.model.norm.weight.detach())

        # Decoder layers
        for layer_idx, layer in enumerate(self.layers):
            layer.init_parameters(
                hf_model.model.layers[layer_idx], rank, world_size)

        del hf_model

    # ── Forward ───────────────────────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            input_ids: Token IDs ``[batch, seq_len]``.

        Returns:
            Logits ``[batch, seq_len, vocab_size]`` (or per-rank shard
            when ``world_size > 1``).
        """
        B, S = input_ids.shape
        device = input_ids.device

        # ── 1. Embedding ─────────────────────────────────────────────────
        hidden = torch.ops.mk_ascendc.embedding(self.embed_tokens, input_ids)
        # hidden shape: [B, S, dim]

        # ── 2. KV cache state ────────────────────────────────────────────
        # Compute slot mapping and position ids from current cache state
        kv_lens_before = self.kv_cache.kv_lens  # [batch]
        offsets = kv_lens_before.unsqueeze(1)  # [batch, 1]
        pos_arange = torch.arange(S, device=device)  # [seq_len]

        position_ids = (offsets + pos_arange).view(-1).long()  # [B * S]
        slot_mapping = position_ids.int()

        q_seqlen = torch.full((B,), S, device=device, dtype=torch.int32)
        kv_seqlen = (kv_lens_before + S).int()

        # ── 3. Decoder layers ────────────────────────────────────────────
        residual = None
        for layer in self.layers:
            hidden, residual = layer(
                hidden, residual, position_ids, self.cos_sin_cache,
                self.kv_cache, slot_mapping, q_seqlen, kv_seqlen,
            )

        # Update KV cache lengths after all layers have written
        self.kv_cache.inc_offset(S)

        # ── 4. Final norm (fused add + rms_norm) ─────────────────────────
        normed, _, _ = self.final_norm(hidden, residual)

        # ── 5. LM Head (vocab-parallel) ──────────────────────────────────
        logits = torch.ops.mk_ascendc.matmul(normed, self.lm_head)  # [B, S, V/ws]
        if self.world_size > 1:
            logits = torch.ops.mk_ascendc.all_gather(logits, self.rank, self.world_size, dim=-1)

        return logits

"""AscendC-based MoE sparse block for Qwen3 MoE models.

Mirrors the C++ ``buildMoeSparseMoeBlock`` pipeline::

    Gate matmul → moe_gating_topk_softmax → moe_init_routing
    → moe_compute_expert_tokens → grouped_matmul (w13) → swiglu
    → grouped_matmul (w2) → moe_finalize_routing_v2 → all_reduce (optional)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Qwen3MoeBlock(nn.Module):
    """Qwen3 MoE sparse expert block using AscendC ops.

    TP strategy: expert count replicated (consistent routing), expert
    weights split along the feature dimension (axis 2) to align with
    attention's hidden-size splitting.

    Args:
        dim: Model hidden dimension.
        n_experts: Total number of experts (not split by TP).
        top_k: Number of active experts per token.
        expert_weight_dim: Intermediate dimension per expert (``moe_intermediate_size``).
        eps: Epsilon for numerical stability. Not directly used in MoE ops.
        rank: Current device rank.
        world_size: TP world size.
        dtype: Data type. Defaults to ``torch.bfloat16``.
    """

    def __init__(
        self,
        dim: int,
        n_experts: int,
        top_k: int,
        expert_weight_dim: int,
        eps: float = 1e-5,
        rank: int = 0,
        world_size: int = 1,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        _dtype = dtype or torch.bfloat16
        self.dim = dim
        self.n_experts = n_experts
        self.top_k = top_k
        self.expert_weight_dim = expert_weight_dim
        self.rank = rank
        self.world_size = world_size

        # Gate projection (replicated — input is all-reduced, need full logits for routing)
        self.gate_weight = nn.Parameter(torch.empty(dim, n_experts, dtype=_dtype))

        # Expert w13: [n_experts, expert_weight_dim*2, dim/ws] — split feature dim (axis 2)
        self.w13_weight = nn.Parameter(
            torch.empty(n_experts, expert_weight_dim * 2, dim // world_size, dtype=_dtype),
        )

        # Expert w2: [n_experts, dim/ws, expert_weight_dim] — split dim dim (axis 1)
        self.w2_weight = nn.Parameter(
            torch.empty(n_experts, dim // world_size, expert_weight_dim, dtype=_dtype),
        )

        # Persistent workspace for moe_finalize_routing_v2
        self.register_buffer(
            "finalize_ws",
            torch.empty(4 * 1024 * 1024, dtype=torch.int32),
            persistent=False,
        )

    @torch.no_grad()
    def init_parameters(self, hf_mlp, rank: int, world_size: int) -> None:
        """Load MoE weights from a HuggingFace ``mlp`` module.

        Expert weights are column-split along the feature dim (axis 2):
        each device stores a column partition of every expert.
        """
        gate_w = hf_mlp.gate.weight.detach()           # [dim, n_experts]
        w13_w = hf_mlp.experts.w13_weight.detach()     # [n_experts, N, dim]
        w2_w = hf_mlp.experts.w2_weight.detach()       # [n_experts, dim, expert_weight_dim]

        if world_size > 1:
            from blockrt.dist.utils import shard_local
            # w13: split K维 (axis 2) → [n_experts, N, dim/ws]
            w13_w = shard_local(w13_w, world_size, 2, rank)
            # w2: split dim (axis 1) → [n_experts, dim/ws, expert_weight_dim]
            w2_w = shard_local(w2_w, world_size, 1, rank)

        self.gate_weight.copy_(gate_w)
        self.w13_weight.copy_(w13_w)
        self.w2_weight.copy_(w2_w)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass of the MoE sparse block.

        Args:
            x: ``[batch * seq_len, dim]`` — post-norm MLP input (used for gate).
            residual: ``[batch * seq_len, dim]`` — residual stream used as
                expert input and skip connection in finalize routing.

        Returns:
            ``[batch * seq_len, dim]`` — MoE output.
        """
        # ── 1. Gate projection ───────────────────────────────────────────
        gate_out = torch.ops.mk_ascendc.matmul(x, self.gate_weight)  # [num_tokens, n_experts]

        # ── 2. Top-K gating softmax ──────────────────────────────────────
        topk_weights, topk_indices, topk_source_rows = (
            torch.ops.mk_ascendc.moe_gating_topk_softmax(gate_out, self.top_k)
        )
        # topk_weights is 1-D [N*K]; reshape to 2-D [N, K] for downstream
        topk_weights = topk_weights.view(-1, self.top_k)

        # ── 3. Init routing: scatter tokens by expert assignment ──────────
        expanded_x, expanded_row_idx, expanded_expert_idx = (
            torch.ops.mk_ascendc.moe_init_routing(residual, topk_source_rows, topk_indices)
        )

        # ── 4. Compute expert token counts (group list) ──────────────────
        group_list = torch.ops.mk_ascendc.moe_compute_expert_tokens(
            expanded_expert_idx, self.n_experts,
        )  # [n_experts] int64

        # ── 5. Grouped matmul w13 (up + gate fused) ──────────────────────
        gmm_up_gate = torch.ops.mk_ascendc.grouped_matmul(
            expanded_x, self.w13_weight, group_list,
        )

        # ── 6. SwiGLU activation ─────────────────────────────────────────
        swiglu_out = torch.ops.mk_ascendc.swiglu(gmm_up_gate)

        # ── 7. Grouped matmul w2 (down projection) ───────────────────────
        gmm_down = torch.ops.mk_ascendc.grouped_matmul(
            swiglu_out, self.w2_weight, group_list,
        )

        # ── 8. Finalize routing: combine expert outputs ──────────────────
        skip2 = torch.empty(0, self.dim, dtype=gmm_down.dtype, device=gmm_down.device)
        bias = torch.empty(0, self.dim, dtype=gmm_down.dtype, device=gmm_down.device)

        output = torch.ops.mk_ascendc.moe_finalize_routing_v2(
            gmm_down, expanded_row_idx, residual,
            skip2, bias, topk_weights, topk_indices,
            self.finalize_ws,
        )

        # ── 9. TP all-reduce ──────────────────────────────────────────────
        if self.world_size > 1:
            output = torch.ops.mk_ascendc.all_reduce_v2(output, self.rank, self.world_size)

        return output

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, n_experts={self.n_experts}, "
            f"top_k={self.top_k}, expert_weight_dim={self.expert_weight_dim}"
        )

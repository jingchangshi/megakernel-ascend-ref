"""Shared expert grouping for the routed MoE up/SwiGLU/down chain."""

def experts_per_tile(
    num_experts: int,
    max_active_experts: int,
    max_group_count: int = 32,
) -> int:
    if num_experts < 1:
        raise ValueError("MoE must contain at least one expert")
    if max_active_experts < 1:
        raise ValueError("MoE must contain at least one routed token")
    if max_group_count < 1:
        raise ValueError("max_group_count must be positive")

    # At most one distinct expert can be activated by each routed row.  Pick
    # the smallest group width which guarantees that all active groups fit in
    # one AIC wave.  Decode/draft with bs=1, topk=8 therefore stays at one
    # expert per tile, while verify with bs=8, topk=8 uses two.
    max_active_experts = min(max_active_experts, num_experts)
    return (max_active_experts + max_group_count - 1) // max_group_count

"""Shared expert parallelism for the routed MoE up/SwiGLU/down chain."""

def expert_tile_count(
    num_experts: int,
    max_active_experts: int,
    aicore_count: int = 32,
) -> int:
    if num_experts < 1:
        raise ValueError("MoE must contain at least one expert")
    if max_active_experts < 1:
        raise ValueError("MoE must contain at least one routed token")
    if aicore_count < 1:
        raise ValueError("aicore_count must be positive")

    # One scheduler tile maps to one AICore lane. Runtime active experts are
    # distributed over these lanes with activeOrdinal = tileId + k*tileCount.
    max_active_experts = min(max_active_experts, num_experts)
    return min(max_active_experts, aicore_count)

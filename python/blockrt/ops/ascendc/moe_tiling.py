"""Shared expert parallelism for the routed MoE up/SwiGLU/down chain."""


def fused_down_tile_n(tokens: int, n: int, k: int, aicore_count: int = 32) -> int:
    """Use the wider tile only when it gives complete, balanced core waves.

    The N512 specialization has K128 and two L1 weight slots. Limiting K to
    those slots avoids extending the tuning result to long-K GEMMs. Smaller
    token counts or N tails retain N256 rather than sacrificing parallelism.
    """
    if min(tokens, n, k, aicore_count) < 1:
        raise ValueError("Fused down tiling requires positive dimensions and core count")
    base_n, wide_n, wide_k, weight_stages = 256, 512, 128, 2
    wide_tasks = tokens * (n // wide_n)
    if (n % wide_n == 0 and k <= wide_k * weight_stages
            and wide_tasks >= aicore_count and wide_tasks % aicore_count == 0):
        return wide_n
    return base_n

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

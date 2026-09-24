"""Shared expert parallelism for the routed MoE up/SwiGLU/down chain."""


def expert_tile_count(
    num_experts: int,
    aicore_count: int = 32,
) -> int:
    """Number of AICore lanes the routed MoE chain stripes its experts over.

    The lane count must be a graph-wide constant: ``SessionDesc`` carries a
    single ``moeExpertsPerTile`` and the skip-inactive callback validates
    every routed op's tile count against it.  Deriving it from the captured
    batch shape breaks graphs that mix batch shapes — e.g. the fused MTP
    draft, whose extend step (num_tokens = num_spec_steps + 1) and recurrent
    decode steps (num_tokens = 1) would otherwise disagree.

    Using every lane regardless of the batch is safe: kernels stripe compact
    active experts as ``ordinal = tileId + k * laneCount`` and the callback
    never dispatches lanes without active experts.
    """
    if num_experts < 1:
        raise ValueError("MoE must contain at least one expert")
    if aicore_count < 1:
        raise ValueError("aicore_count must be positive")
    return min(num_experts, aicore_count)

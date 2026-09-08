"""Shared expert grouping for the routed MoE up/SwiGLU/down chain."""

import os


def experts_per_tile(num_experts: int) -> int:
    value = int(os.environ.get("MK_MOE_EXPERTS_PER_TILE", "2"))
    if value < 1:
        raise ValueError("MK_MOE_EXPERTS_PER_TILE must be a positive integer")
    if num_experts < 1:
        raise ValueError("MoE must contain at least one expert")
    return min(value, num_experts)

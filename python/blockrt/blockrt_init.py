"""blockrt init operation module."""

import torch

__all__ = [
    "blockrt_init",
    "blockrt_force_init",
]


def blockrt_init() -> None:
    """blockrt init operation."""
    pass
    #torch.ops.blockrt.blockrt_init_op()


def blockrt_force_init() -> None:
    """blockrt force init operation."""
    pass
    #torch.ops.blockrt.blockrt_force_init_op()

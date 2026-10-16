"""Process scheduling policy, captured once before graph/model construction."""

import os

SCHEDULING_MODE = os.environ.get("SCHEDULING_MODE", "dynamic")
if SCHEDULING_MODE not in ("dynamic", "static"):
    raise ValueError("SCHEDULING_MODE must be dynamic or static")


def moe_callback_options(num_experts: int, skip_steps: int = 2) -> dict:
    """Use fixed MoE tiles in static graphs; retain SkipInactive dynamically.

    Target and MTP captures share the process policy. Inactive-expert checks
    remain inside the operators; static execution never calls an AICPU callback.
    """
    if SCHEDULING_MODE == "static":
        return {"callback": None, "num_experts": 0, "skip_steps": 0}
    return {
        "callback": "libskip_inactive_callback.so",
        "num_experts": num_experts,
        "skip_steps": skip_steps if num_experts else 0,
    }

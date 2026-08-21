"""Shared registry helpers for capture-aware custom ops.

All ``torch.ops.mk_triton.*`` / ``torch.ops.mk_ascendc.*`` implementations check the
capture context via ``_get_capture_context()`` before executing.  When a
``DAGCapture`` is active, ops record themselves instead of running their kernel.
"""

from __future__ import annotations

import contextvars
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from blockrt.runtime.tracer import DAGCapture

_capture_ctx: contextvars.ContextVar[DAGCapture | None] = contextvars.ContextVar(
    "dag_capture", default=None
)


def _get_capture_context() -> DAGCapture | None:
    """Return the active ``DAGCapture``, or ``None`` if in eager mode."""
    return _capture_ctx.get()


# ── Layer/stage-id context ────────────────────────────────────────────────
# Tags the current model region so that OpNodes captured during that region's
# forward() can be grouped for dumping.  Each region has a *stage label*:
#
#     "layer0", "layer1", ...   → a Glm52DecoderLayer  (files: ``layerN_...``)
#     "embed"                   → token embedding      (files: ``embed_...``)
#     "final_norm"              → final RMSNorm        (files: ``final_norm_...``)
#     "lm_head"                 → LM head              (files: ``lm_head_...``)
#
# The default ``""`` means "no region tagged" — a captured node falling through
# with an empty label is a coding error that we want to surface, not paper over
# with a meaningless ``-1``.
_layer_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar(
    "dag_layer_id", default=""
)


def _get_layer_id() -> str:
    """Return the currently-active stage label (``""`` if none)."""
    return _layer_id_ctx.get()


def _set_layer_id(label: str) -> contextvars.Token:
    """Set the current stage label; returns the reset token."""
    return _layer_id_ctx.set(label)


def _reset_layer_id(token: contextvars.Token) -> None:
    """Reset the stage label using the token from :func:`_set_layer_id`."""
    _layer_id_ctx.reset(token)

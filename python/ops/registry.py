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

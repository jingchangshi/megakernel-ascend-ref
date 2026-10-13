"""Process scheduling policy, captured once before graph/model construction."""

import os

SCHEDULING_MODE = os.environ.get("SCHEDULING_MODE", "dynamic")
if SCHEDULING_MODE not in ("dynamic", "static"):
    raise ValueError("SCHEDULING_MODE must be dynamic or static")

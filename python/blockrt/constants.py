"""Project-level constants shared across the Python package."""

import os
from pathlib import Path

# constants.py lives at <megakernel>/python/blockrt/constants.py.
# PROJECT_ROOT = python/ (package root, 2 parents up from this file).
# MEGA_KERNEL_DIR = <megakernel>/ (project root, env var or 3 parents up).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEGA_KERNEL_DIR = Path(os.environ.get("MEGA_KERNEL_DIR", PROJECT_ROOT.parent))
MEGA_KERNEL_HOME = Path(os.environ.get("MEGA_KERNEL_HOME", MEGA_KERNEL_DIR / "output"))

def kernel_object_path(op_name: str, object_name: str | None = None) -> str:
    object_name = object_name if object_name is not None else op_name
    return str(MEGA_KERNEL_HOME / "examples" / "operators" / op_name / f"{object_name}.o")
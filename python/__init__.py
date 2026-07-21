"""blockrt Python package."""

import importlib.machinery
import importlib.util
import ctypes
import logging
import os
import sys
from pathlib import Path
from typing import Any

import torch

if not hasattr(torch, "ops"):
    raise RuntimeError("PyTorch is required but torch.ops is not available")

from .__version__ import __version__


def init_logging() -> logging.Logger:
    """Initialize logging configuration."""
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(filename)s:%(lineno)d [%(levelname)s]: %(message)s",
    )
    return logging.getLogger(__name__)


logger = init_logging()


def _load_library(filename: str) -> Any:
    """Load the C++ library.

    Args:
        filename: Name of the library file.

    Returns:
        Any: The loaded library.

    Raises:
        RuntimeError: If the library cannot be loaded.
    """
    lib_path = Path(__file__).parent / filename

    try:
        torch.ops.load_library(str(lib_path))
        return lib_path
    except Exception as e:
        raise RuntimeError(f"Failed to load library from {lib_path}") from e


def _load_pybind_module(module_name: str) -> None:
    """Locate and load a pybind11 .so module, registering it in sys.modules.

    Searches directories for a .so whose filename starts with *module_name*
    (handles the ``.cpython-3XY-<platform>-gnu.so`` suffix added by pybind11).

    Preloads any ``lib*.so`` dependencies found in the same directory so the
    dynamic linker can resolve them before loading the pybind module.

    Search order: MEGA_KERNEL_HOME/lib, PROJECT_ROOT/output/lib.

    Args:
        module_name: The Python module name (e.g. ``"ascendmk_rt"``).
    """
    _pkg_dir = os.path.dirname(os.path.abspath(__file__))
    _project_root = os.path.normpath(os.path.join(_pkg_dir, ".."))
    _mega_home = os.environ.get("MEGA_KERNEL_HOME")
    _default_home = os.path.join(_project_root, "output")

    search_dirs = []
    if _mega_home:
        search_dirs.append(os.path.join(_mega_home, "lib"))
    search_dirs.append(os.path.join(_default_home, "lib"))
    search_dirs = list(dict.fromkeys(search_dirs))

    for search_dir in search_dirs:
        if not os.path.isdir(search_dir):
            continue
        for fname in os.listdir(search_dir):
            if fname.startswith(module_name) and fname.endswith(".so"):
                # Preload shared-library dependencies (lib*.so) in the same
                # directory so the dynamic linker can find them.
                for dep in os.listdir(search_dir):
                    if dep.startswith("lib") and dep.endswith(".so"):
                        try:
                            ctypes.CDLL(os.path.join(search_dir, dep), mode=ctypes.RTLD_GLOBAL)
                        except OSError:
                            pass
                so_path = os.path.join(search_dir, fname)
                loader = importlib.machinery.ExtensionFileLoader(module_name, so_path)
                spec = importlib.util.spec_from_loader(module_name, loader)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = mod
                loader.exec_module(mod)
                return

    raise FileNotFoundError(
        f"{module_name}*.so not found. Searched: {search_dirs}"
    )

_load_pybind_module("ascendmk_dp")
_load_pybind_module("ascendmk_rt")

# _load_library("libblockrt.so")

from . import models  # noqa: E402

__all__ = [
    "logger",
    "models",
    "__version__",
]

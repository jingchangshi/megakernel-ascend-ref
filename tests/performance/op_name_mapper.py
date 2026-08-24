"""OpId -> KernelName mapping utilities.

Loads op_name_map_*.txt files produced by mega_init_ctx and resolves
numeric opId identifiers to human-readable kernel names for profile reports.
"""

import os
import glob
from typing import Dict


def load_op_name_maps(map_dir: str) -> Dict[str, str]:
    """Scan map_dir for op_name_map_*.txt files and merge into a flat
    opId -> kernelName dict.

    All mapping files are merged -- last file wins on conflicting opIds.
    Returns empty dict if no files found or map_dir doesn't exist.
    """
    maps: Dict[str, str] = {}
    if not map_dir or not os.path.isdir(map_dir):
        return maps
    pattern = os.path.join(map_dir, "**", "op_name_map_*.txt")
    for path in sorted(glob.glob(pattern, recursive=True)):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t", 1)
                if len(parts) == 2:
                    maps[parts[0]] = parts[1]
        print(f"  Loaded op name mappings from {path}")
    return maps


def resolve_op_name(name: str, op_maps: Dict[str, str]) -> str:
    """Resolve 'opId_tileId' -> 'kernelName_tileId' if mapping available.

    Returns the original name if no mapping found or name has no underscore.
    """
    if "_" not in name or not op_maps:
        return name
    op_id, rest = name.split("_", 1)
    kernel_name = op_maps.get(op_id)
    if kernel_name:
        return f"{kernel_name}_{rest}"
    return name

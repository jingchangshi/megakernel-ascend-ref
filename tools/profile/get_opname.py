#!/usr/bin/env python3
"""Parse opId -> op_name mappings from DAG node dump files or legacy logs.

Supports three input modes:

1. **Directory mode** (preferred): ``get_opname.py <dir>``
   Looks for ``dag_nodes_target.txt`` and ``dag_nodes_draft.txt`` inside the
   directory.  When both are present, outputs a JSON object::

       {"target": ["matmul", ...], "draft": ["rmsnorm", ...], "target_count": N}

   When only one file is found, outputs a plain CSV (backward compatible).

2. **Single DAG-nodes file**: ``get_opname.py dag_nodes_target.txt``
   Parses the new tab-separated format written by
   ``Glm52MegaKernel._dump_dag_nodes_to_file`` and outputs a CSV.

3. **Legacy DumpOpHandles log**: ``get_opname.py ophandle.log``
   Parses the ``[DumpOpHandles]=====BEGIN=====`` block written by the C++
   ``LaunchPlan::DumpOpHandles`` and outputs a CSV.  This mode is kept for
   backward compatibility with existing log files.

The JSON output from directory mode is consumed by ``mega_profile.sh`` which
passes ``--op_names_json`` to ``to_json.py`` so that target and draft model
operators can be distinguished in the trace via ``T_``/``D_`` name prefixes.
"""

import argparse
import json
import os
import re
import sys


# ------------------------------------------------------------------------- #
# DAG nodes dump parser (new format)                                        #
# ------------------------------------------------------------------------- #

_OP_RE = re.compile(r"opId=(\d+)\top=([^\t]+)")
_GRAPH_ID_RE = re.compile(r"#\s*GRAPH_ID=(\d+)")
_MODEL_RE = re.compile(r"#\s*MODEL=(\S+)")


def parse_dag_nodes_file(filepath: str) -> tuple[list[str], bool, int, str]:
    """Parse a DAG nodes dump file.

    Format (written by ``_dump_dag_nodes_to_file``)::

        # MODEL=TARGET
        # GRAPH_ID=1
        # TIMESTAMP=2026-09-29T12:00:00
        # TP_RANK=0
        # NODE_COUNT=200
        opId=0<TAB>op=matmul<TAB>layer_id=layer0<TAB>inputs=...<TAB>outputs=...
        ...

    Returns ``(op_names, is_dag_format, graph_id, model_tag)`` where:
      * *op_names* is a list indexed by opId
      * *is_dag_format* is True when the file was recognised as a DAG dump
      * *graph_id* is the C++ graph identity from the header (0 if absent)
      * *model_tag* is the model label from the header ("" if absent)
    """
    op_names: list[str] = []
    is_dag_format = False
    graph_id = 0
    model_tag = ""

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if line.startswith("# MODEL="):
                    is_dag_format = True
                    m = _MODEL_RE.match(line)
                    if m:
                        model_tag = m.group(1).strip()
                elif line.startswith("# GRAPH_ID="):
                    is_dag_format = True
                    m = _GRAPH_ID_RE.match(line)
                    if m:
                        graph_id = int(m.group(1))
                continue
            match = _OP_RE.search(line)
            if match:
                is_dag_format = True
                op_id = int(match.group(1))
                op_name = match.group(2).strip()
                while len(op_names) <= op_id:
                    op_names.append("")
                op_names[op_id] = op_name

    return op_names, is_dag_format, graph_id, model_tag


# ------------------------------------------------------------------------- #
# Legacy DumpOpHandles parser                                               #
# ------------------------------------------------------------------------- #

_BEGIN_TAG = "[DumpOpHandles]=====BEGIN====="
_OPNAME_RE = re.compile(r"opName:(\S+)")
_OPID_RE = re.compile(r"opId:(\d+)")


def parse_legacy_dumpophandles(filepath: str) -> list[str]:
    """Parse a legacy ``[DumpOpHandles]=====BEGIN=====`` ... END log.

    The C++ ``LaunchPlan::DumpOpHandles`` writes one line per op in opId
    order containing ``opId:N`` and ``opName:NAME``.  This parser preserves
    that order so the resulting list is indexed by opId.
    """
    op_names: list[str] = []
    started = False

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not started:
                if _BEGIN_TAG in line:
                    started = True
                continue
            if "[DumpOpHandles]" in line and "END" in line:
                break
            # Prefer opId-indexed insertion when available; fall back to
            # append order for very old logs that lack the opId: field.
            opid_match = _OPID_RE.search(line)
            name_match = _OPNAME_RE.search(line)
            if name_match:
                op_name = name_match.group(1)
                if opid_match:
                    op_id = int(opid_match.group(1))
                    while len(op_names) <= op_id:
                        op_names.append("")
                    op_names[op_id] = op_name
                else:
                    op_names.append(op_name)

    return op_names


# ------------------------------------------------------------------------- #
# Unified single-file parser                                                #
# ------------------------------------------------------------------------- #

def parse_opname_file(filepath: str) -> list[str]:
    """Auto-detect format and return op names indexed by opId."""
    op_names, is_dag, _, _ = parse_dag_nodes_file(filepath)
    if is_dag:
        return op_names
    return parse_legacy_dumpophandles(filepath)


# ------------------------------------------------------------------------- #
# Directory parser (target + draft)                                         #
# ------------------------------------------------------------------------- #

def parse_directory(dirpath: str) -> str:
    """Parse ``dag_nodes_target.txt`` and ``dag_nodes_draft.txt`` from a directory.

    Returns:
        - JSON string with ``target``, ``draft``, ``target_count``, and
          ``graph_id_map`` when DAG files with GRAPH_ID headers are present.
          ``graph_id_map`` maps ``graph_id → model_tag`` ("target"/"draft")
          so ``to_json.py`` can resolve op names per-graph.
        - JSON string with ``target``/``draft``/``target_count`` when both
          files are present but lack GRAPH_ID headers (Plan B fallback).
        - CSV string when only one file is found.
        - Empty string when neither file exists.
    """
    target_file = os.path.join(dirpath, "dag_nodes_target.txt")
    draft_file = os.path.join(dirpath, "dag_nodes_draft.txt")

    target_names: list[str] = []
    draft_names: list[str] = []
    target_graph_id = 0
    draft_graph_id = 0
    target_tag = "target"
    draft_tag = "draft"

    if os.path.isfile(target_file):
        target_names, _, target_graph_id, target_tag = parse_dag_nodes_file(target_file)
        print(f"  [get_opname] target: {len(target_names)} ops, graph_id={target_graph_id} "
              f"from {target_file}", file=sys.stderr, flush=True)

    if os.path.isfile(draft_file):
        draft_names, _, draft_graph_id, draft_tag = parse_dag_nodes_file(draft_file)
        print(f"  [get_opname] draft: {len(draft_names)} ops, graph_id={draft_graph_id} "
              f"from {draft_file}", file=sys.stderr, flush=True)

    if target_names and draft_names:
        graph_id_map: dict[str, str] = {}
        if target_graph_id:
            graph_id_map[str(target_graph_id)] = "target"
        if draft_graph_id:
            graph_id_map[str(draft_graph_id)] = "draft"
        result = {
            "target": target_names,
            "draft": draft_names,
            "target_count": len(target_names),
        }
        if graph_id_map:
            result["graph_id_map"] = graph_id_map
        return json.dumps(result)

    if target_names:
        return ",".join(target_names)

    if draft_names:
        return ",".join(draft_names)

    return ""


# ------------------------------------------------------------------------- #
# CLI                                                                       #
# ------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse opId->op_name mappings from DAG node dumps or legacy logs."
    )
    parser.add_argument(
        "path",
        type=str,
        help="Directory containing dag_nodes_target.txt and dag_nodes_draft.txt, "
             "or a single DAG nodes file, or a legacy DumpOpHandles log.",
    )
    args = parser.parse_args()

    if os.path.isdir(args.path):
        result = parse_directory(args.path)
    else:
        result = ",".join(parse_opname_file(args.path))

    print(result)


if __name__ == "__main__":
    main()

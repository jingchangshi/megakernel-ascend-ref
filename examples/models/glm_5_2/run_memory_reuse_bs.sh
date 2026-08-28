#!/bin/bash
# Compare Python capture/session memory across batch sizes in fresh processes.
# Usage: BATCH_SIZES="1,2,4,8" NUM_LAYERS=1 bash run_memory_reuse_bs.sh 4 5 6 7

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [[ $# -gt 0 ]]; then
    DEVS=("$@")
else
    DEVS=(4 5 6 7)
fi
BATCH_SIZES="${BATCH_SIZES:-1,2,4,8}"
NUM_LAYERS="${NUM_LAYERS:-1}"
ITERATIONS="${ITERATIONS:-1}"
WEIGHTS="${WEIGHTS:-synthetic}"
RUN_ROOT="${RUN_ROOT:-memory_reuse_bs_$(date -u +%Y%m%dT%H%M%SZ)}"
LOG_ROOT="$SCRIPT_DIR/../../../logs/glm_5_2/$RUN_ROOT"
SUMMARY="$LOG_ROOT/memory_summary.jsonl"

mkdir -p "$LOG_ROOT"
: > "$SUMMARY"

echo "[memory-reuse] batch_sizes=$BATCH_SIZES devices=${DEVS[*]} (single process per rank)"
RUN_ID="$RUN_ROOT" \
NUM_LAYERS="$NUM_LAYERS" \
ITERATIONS="$ITERATIONS" \
BATCH_SIZES="$BATCH_SIZES" \
WEIGHTS="$WEIGHTS" \
REPORT_MEMORY=1 \
    bash "$SCRIPT_DIR/run_tp2.sh" "${DEVS[@]}"

for rank_log in "$LOG_ROOT"/tp_rank*.log; do
    sed -n 's/^\[MEMORY_REUSE\] //p' "$rank_log" >> "$SUMMARY"
done

echo "[memory-reuse] summary: $SUMMARY"
python3 - "$SUMMARY" <<'PY'
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
print("BS rank graphs released_GiB graph_delta_GiB after_GiB peak_GiB reserved_GiB")
for row in rows:
    gib = 1024 ** 3
    print(
        f"{row['batch_size']:>2} {row['rank']:>4} {row['resident_graphs']:>6} "
        f"{row.get('released_storage_bytes', 0) / gib:>12.3f} "
        f"{row['graph_allocated_delta'] / gib:>15.3f} "
        f"{row['after_allocated'] / gib:>9.3f} "
        f"{row['peak_allocated'] / gib:>8.3f} "
        f"{row['after_reserved'] / gib:>12.3f}"
    )
PY

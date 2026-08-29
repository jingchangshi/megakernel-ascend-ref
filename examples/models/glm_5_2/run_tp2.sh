#!/bin/bash
# Launch GLM5.2 TP forward test — N ranks on N NPU devices.
# Usage:  bash run_tp2.sh [dev0 dev1 ... devN]
#         bash run_tp2.sh                  # → default devices 0 2
#         bash run_tp2.sh 0 1              # → TP2, devices 0 1
#         bash run_tp2.sh 0 1 2 3          # → TP4, devices 0 1 2 3

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEST_SCRIPT="$SCRIPT_DIR/test_forward.py"

if [[ $# -ge 1 ]]; then
    DEVS=("$@")
else
    DEVS=(0 2)  # defaults
fi

TP_SIZE=${#DEVS[@]}
NUM_LAYERS="${NUM_LAYERS:-20}"
ITERATIONS="${ITERATIONS:-100}"
BATCH_SIZE="${BATCH_SIZE:-8}"
BATCH_SIZES="${BATCH_SIZES:-}"
WEIGHTS="${WEIGHTS:-real}"
REPORT_MEMORY="${REPORT_MEMORY:-0}"
REPORT_MEMORY_ARGS=()
if [[ "$REPORT_MEMORY" == "1" ]]; then
    REPORT_MEMORY_ARGS+=(--report-memory)
fi
BATCH_SIZES_ARGS=()
if [[ -n "$BATCH_SIZES" ]]; then
    BATCH_SIZES_ARGS+=(--batch-sizes "$BATCH_SIZES")
fi
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/../../../logs/glm_5_2/$RUN_ID}"
mkdir -p "$LOG_DIR"

echo "[run_tp] launching $TP_SIZE ranks on devices: ${DEVS[*]}"
echo "[run_tp] layers=$NUM_LAYERS iterations=$ITERATIONS batch_size=$BATCH_SIZE weights=$WEIGHTS"
echo "[run_tp] log directory: $LOG_DIR"

# ── Start all ranks ───────────────────────────────────────────────────
PIDS=()
LOGS=()
for i in "${!DEVS[@]}"; do
    dev="${DEVS[$i]}"
    log="$LOG_DIR/tp_rank${i}.log"
    echo "[run_tp] starting rank $i on npu:$dev ..."
    python "$TEST_SCRIPT" \
        --tp_size $TP_SIZE \
        --rank $i \
        --device_id "$dev" \
        --num_layers "$NUM_LAYERS" \
        --iterations "$ITERATIONS" \
        --batch-size "$BATCH_SIZE" \
        "${BATCH_SIZES_ARGS[@]}" \
        --weights "$WEIGHTS" \
        "${REPORT_MEMORY_ARGS[@]}" \
        > "$log" 2>&1 &
    PIDS[$i]=$!
    LOGS[$i]="$log"
    sleep 0.5
done

echo "[run_tp] pids: ${PIDS[*]}"
echo "[run_tp] logs: ${LOGS[*]}"
echo "[run_tp] waiting ..."

# ── Wait for all to finish ─────────────────────────────────────────────
ALL_OK=1
for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then
        RC=0
    else
        RC=$?
    fi
    echo "[run_tp] rank$i exit code=$RC"
    if [[ $RC -ne 0 ]]; then
        ALL_OK=0
    fi
done

if [[ $ALL_OK -eq 1 ]]; then
    echo "[run_tp] SUCCESS — all $TP_SIZE ranks completed."
    echo ""
    for i in "${!LOGS[@]}"; do
        echo "────── rank $i output ──────"
        tail -5 "${LOGS[$i]}"
        echo ""
    done
    exit 0
else
    echo "[run_tp] FAILURE — check logs."
    echo ""
    for i in "${!LOGS[@]}"; do
        echo "────── rank $i (tail 20) ──────"
        tail -20 "${LOGS[$i]}"
        echo ""
    done
    exit 1
fi

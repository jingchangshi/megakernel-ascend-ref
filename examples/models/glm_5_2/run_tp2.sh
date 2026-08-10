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

echo "[run_tp] launching $TP_SIZE ranks on devices: ${DEVS[*]}"

# ── Start all ranks ───────────────────────────────────────────────────
PIDS=()
LOGS=()
for i in "${!DEVS[@]}"; do
    dev="${DEVS[$i]}"
    log="/tmp/tp_rank${i}.log"
    echo "[run_tp] starting rank $i on npu:$dev ..."
    python "$TEST_SCRIPT" \
        --tp_size $TP_SIZE \
        --rank $i \
        --device_id "$dev" \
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
    wait "${PIDS[$i]}"
    RC=$?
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

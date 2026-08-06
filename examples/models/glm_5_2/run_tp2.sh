#!/bin/bash
# Launch GLM5.2 TP2 forward test — two ranks, two NPU devices.
# Usage:  bash run_tp2.sh [device_id_0 device_id_1]
#         bash run_tp2.sh                # → devices 0 1
#         bash run_tp2.sh 1 3            # → devices 1 3

set -euo pipefail

TP_SIZE=2
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEST_SCRIPT="$SCRIPT_DIR/test_forward.py"

if [[ $# -ge 2 ]]; then
    DEVS=("$1" "$2")
else
    DEVS=(0 2)  # defaults
fi

echo "[run_tp2] launching 2 ranks on devices: ${DEVS[0]} ${DEVS[1]}"

# ── Start rank 0 ────────────────────────────────────────────────────────
echo "[run_tp2] starting rank 0 on npu:${DEVS[0]} ..."
python "$TEST_SCRIPT" \
    --tp_size $TP_SIZE \
    --rank 0 \
    --device_id "${DEVS[0]}" \
    > /tmp/tp2_rank0.log 2>&1 &
PID0=$!

# ── Start rank 1 ────────────────────────────────────────────────────────
echo "[run_tp2] starting rank 1 on npu:${DEVS[1]} ..."
python "$TEST_SCRIPT" \
    --tp_size $TP_SIZE \
    --rank 1 \
    --device_id "${DEVS[1]}" \
    > /tmp/tp2_rank1.log 2>&1 &
PID1=$!

echo "[run_tp2] pids: rank0=$PID0  rank1=$PID1"
echo "[run_tp2] logs: /tmp/tp2_rank0.log  /tmp/tp2_rank1.log"
echo "[run_tp2] waiting ..."

# ── Wait for both to finish ─────────────────────────────────────────────
wait $PID0
RC0=$?
wait $PID1
RC1=$?

echo "[run_tp2] rank0 exit code=$RC0  rank1 exit code=$RC1"

if [[ $RC0 -eq 0 && $RC1 -eq 0 ]]; then
    echo "[run_tp2] SUCCESS — both ranks completed."
    echo ""
    echo "────── rank 0 output ──────"
    tail -5 /tmp/tp2_rank0.log
    echo ""
    echo "────── rank 1 output ──────"
    tail -5 /tmp/tp2_rank1.log
    exit 0
else
    echo "[run_tp2] FAILURE — check logs above."
    echo ""
    echo "────── rank 0 (tail 20) ──────"
    tail -20 /tmp/tp2_rank0.log
    echo ""
    echo "────── rank 1 (tail 20) ──────"
    tail -20 /tmp/tp2_rank1.log
    exit 1
fi

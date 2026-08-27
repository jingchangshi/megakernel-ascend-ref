#!/usr/bin/env bash
# Launch the GLM-5.2 MTP test with one process per NPU device.
#
# Usage:
#   bash python/run_mtp_tp2.sh          # TP2 on devices 0 and 1
#   bash python/run_mtp_tp2.sh 4 5      # TP2 on devices 4 and 5
#   bash python/run_mtp_tp2.sh 0 1 2 3 4 # TP4 on devices 0, 1, 2 and 3
#
# Optional environment variables:
#   DIST_INIT_METHOD=tcp://127.0.0.1:29502
#   MTP_TP_LOG_DIR=/tmp/mtp_tp_logs
#   MTP_TEST_ARGS="--num-spec-steps 7 --main-layers 4"

set -u -o pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEST_SCRIPT="$SCRIPT_DIR/test_mtp.py"

if [[ ! -f "$TEST_SCRIPT" ]]; then
    echo "[run_mtp_tp] test script not found: $TEST_SCRIPT" >&2
    exit 1
fi

if [[ $# -gt 0 ]]; then
    DEVS=("$@")
else
    DEVS=(0 1)
fi

TP_SIZE=${#DEVS[@]}
# DIST_INIT_METHOD=${DIST_INIT_METHOD:-tcp://127.0.0.1:29502}
LOG_DIR=${MTP_TP_LOG_DIR:-/tmp/mtp_tp_${USER:-user}_$$}
PYTHON_BIN=${PYTHON_BIN:-python}
mkdir -p "$LOG_DIR"

# Split optional test arguments in the same way as ordinary shell arguments.
# shellcheck disable=SC2206
EXTRA_ARGS=(${MTP_TEST_ARGS:-})

PIDS=()
LOGS=()

terminate_children() {
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
        fi
    done
}
trap terminate_children INT TERM

echo "[run_mtp_tp] launching TP${TP_SIZE} on devices: ${DEVS[*]}"
# echo "[run_mtp_tp] init method: $DIST_INIT_METHOD"
echo "[run_mtp_tp] logs: $LOG_DIR"

for rank in "${!DEVS[@]}"; do
    device_id=${DEVS[$rank]}
    log="$LOG_DIR/rank${rank}.log"
    echo "[run_mtp_tp] starting rank $rank on npu:$device_id"
    PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"\
    "$PYTHON_BIN" -u "$TEST_SCRIPT" \
        --tp-size "$TP_SIZE" \
        --rank "$rank" \
        --device-id "$device_id" \
        # --dist-init-method "$DIST_INIT_METHOD" \
        "${EXTRA_ARGS[@]}" \
        >"$log" 2>&1 &
    PIDS[$rank]=$!
    LOGS[$rank]="$log"
done

echo "[run_mtp_tp] pids: ${PIDS[*]}"
echo "[run_mtp_tp] waiting for all ranks..."

ALL_OK=1
for rank in "${!PIDS[@]}"; do
    if wait "${PIDS[$rank]}"; then
        rc=0
    else
        rc=$?
        ALL_OK=0
    fi
    echo "[run_mtp_tp] rank $rank exit code=$rc"
done

trap - INT TERM

if [[ $ALL_OK -eq 1 ]]; then
    echo "[run_mtp_tp] SUCCESS — all $TP_SIZE ranks completed."
    tail_lines=10
else
    echo "[run_mtp_tp] FAILURE — inspect the rank logs below."
    tail_lines=50
fi

for rank in "${!LOGS[@]}"; do
    echo "────── rank $rank (tail $tail_lines) ──────"
    tail -n "$tail_lines" "${LOGS[$rank]}"
    echo
done

if [[ $ALL_OK -eq 1 ]]; then
    exit 0
fi
exit 1

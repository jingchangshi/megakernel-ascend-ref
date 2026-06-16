#!/bin/bash
# Usage: ./run_qwen3_test.sh [tp_size] [device_ids]
#   tp_size:     number of TP ranks (default: 2)
#   device_ids:  comma-separated device IDs (default: "10,12")
set -euo pipefail

TP_SIZE=${1:-2}
DEVICE_IDS=${2:-"10,12"}

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${SCRIPT_DIR}/../../.."

source set_env.sh
source /home/l00586294/shmem/install/set_env.sh

export MEGA_KERNEL_HOME="${MEGA_KERNEL_HOME:-$(pwd)/output}"

echo "=== Launching Qwen3 test: TP_SIZE=${TP_SIZE} DEVICE_IDS=${DEVICE_IDS} ==="

PIDS=()
for rank in $(seq 0 $((TP_SIZE - 1))); do
    dev=$(echo $DEVICE_IDS | cut -d',' -f$((rank + 1)))
    echo "  Starting rank ${rank} on device ${dev}"
    DEVICE_ID=$dev TP_SIZE=$TP_SIZE RANK_ID=$rank \
        python3 examples/models/qwen3-30B/test_forward.py &
    PIDS+=($!)
done

FAIL=0
for i in "${!PIDS[@]}"; do
    wait ${PIDS[$i]} || { echo "  rank ${i} (PID ${PIDS[$i]}) FAILED"; FAIL=1; }
done

echo ""
echo "============================================"
if [ $FAIL -eq 0 ]; then
    echo "ALL RANKS PASSED"
else
    echo "SOME RANKS FAILED"
fi
echo "============================================"

exit $FAIL

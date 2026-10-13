#!/bin/bash
# Usage: ./run_qwen3_test.sh [tp_size] [device_ids]
#   tp_size:     number of TP ranks (default: 1)
#   device_ids:  comma-separated device IDs (default: "14")
set -euo pipefail

TP_SIZE=${1:-1}
DEVICE_IDS=${2:-"14"}

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${SCRIPT_DIR}/../../.."

if [[ -n ${MK_DEV_ENV:-} ]]; then
    set +u
    source "$MK_DEV_ENV" >/dev/null
    set -euo pipefail
elif [[ -z ${ASCEND_TOOLKIT_HOME:-} ]]; then
    set +u
    source set_env.sh >/dev/null
    set -euo pipefail
fi
: "${SHMEM_HOME_PATH:?Source the development environment or set MK_DEV_ENV}"
set +u
source "$SHMEM_HOME_PATH/set_env.sh" >/dev/null
set -euo pipefail
IFS=',' read -r -a devices <<< "$DEVICE_IDS"
[[ ${#devices[@]} -eq $TP_SIZE ]] || { echo 'device_ids must contain one device per rank' >&2; exit 2; }

export MEGA_KERNEL_HOME="${MEGA_KERNEL_HOME:-$(pwd)/output}"

echo "=== Launching Qwen3 test: TP_SIZE=${TP_SIZE} DEVICE_IDS=${DEVICE_IDS} ==="

PIDS=()
for rank in $(seq 0 $((TP_SIZE - 1))); do
    dev=${devices[$rank]}
    echo "  Starting rank ${rank} on device ${dev}"
    DEVICE_ID=$dev TP_SIZE=$TP_SIZE RANK_ID=$rank \
        python3 -u examples/models/qwen3-30B/test_forward.py &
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

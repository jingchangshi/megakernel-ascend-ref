#!/bin/bash
# Usage:
#   ./run_all_reduce.sh <rankSize> <device_range>
#
# Examples:
#   ./run_all_reduce.sh 2 0-1
#   ./run_all_reduce.sh 4 0-3
#   ./run_all_reduce.sh 4 4-7
#   ./run_all_reduce.sh 8 0-7

set -euo pipefail

if [ $# -ne 2 ]; then
    echo "Usage: $0 <rankSize> <device_range>"
    echo ""
    echo "Examples:"
    echo "  $0 2 0-1"
    echo "  $0 4 0-3"
    echo "  $0 8 0-7"
    exit 1
fi

RANK_SIZE=$1
DEVICE_RANGE=$2

# ── Validate rank size ──
if ! [[ "$RANK_SIZE" =~ ^[0-9]+$ ]] || [ "$RANK_SIZE" -le 0 ]; then
    echo "ERROR: invalid rankSize: $RANK_SIZE"
    exit 1
fi

# ── Parse device range: A-B ──
if [[ "$DEVICE_RANGE" =~ ^([0-9]+)-([0-9]+)$ ]]; then
    DEVICE_BEGIN=${BASH_REMATCH[1]}
    DEVICE_END=${BASH_REMATCH[2]}
else
    echo "ERROR: invalid device range: $DEVICE_RANGE"
    echo "Expected format: A-B, for example 0-3"
    exit 1
fi

if [ "$DEVICE_BEGIN" -gt "$DEVICE_END" ]; then
    echo "ERROR: invalid device range: $DEVICE_RANGE"
    echo "DEVICE_BEGIN must be <= DEVICE_END"
    exit 1
fi

# Generate device list.
# Example:
#   0-3 -> (0 1 2 3)
#   4-7 -> (4 5 6 7)
DEVICES=()
for ((dev=DEVICE_BEGIN; dev<=DEVICE_END; dev++)); do
    DEVICES+=("$dev")
done

DEVICE_COUNT=${#DEVICES[@]}

# rankSize should match device count to avoid accidentally launching
# only part of the specified device range.
if [ "$DEVICE_COUNT" -ne "$RANK_SIZE" ]; then
    echo "ERROR: rankSize=$RANK_SIZE, but device range $DEVICE_RANGE contains $DEVICE_COUNT devices"
    exit 1
fi

# ── Environment ──
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${SCRIPT_DIR}/../../../"

source set_env.sh
source "${SHMEM_HOME_PATH}/set_env.sh"

EXE=./build/examples/operators/all_reduce_exe
export MEGA_KERNEL_HOME="${MEGA_KERNEL_HOME:-$(pwd)/output}"

if [ ! -x "$EXE" ]; then
    echo "ERROR: executable not found: $EXE"
    exit 1
fi

# ── Launch ──
echo "=== Launching all_reduce ==="
echo "    rankSize : $RANK_SIZE"
echo "    devices  : ${DEVICES[*]}"
echo ""

PIDS=()

for ((rank=0; rank<RANK_SIZE; rank++)); do
    dev=${DEVICES[$rank]}

    "$EXE" "$dev" "$rank" "$RANK_SIZE" &
    pid=$!
    PIDS+=("$pid")

    echo "  rank=$rank  pid=$pid  device=$dev"
done

# ── Wait ──
FINAL_RET=0

for ((rank=0; rank<RANK_SIZE; rank++)); do
    pid=${PIDS[$rank]}

    # Use if here instead of bare `wait`, otherwise set -e would make
    # the script exit immediately when one rank returns non-zero.
    if wait "$pid"; then
        echo "  rank=$rank PASSED"
    else
        ret=$?
        echo "  rank=$rank FAILED: exit=$ret"
        FINAL_RET=$ret
    fi
done

echo ""
echo "============================================"

if [ "$FINAL_RET" -eq 0 ]; then
    echo "ALL all_reduce tests PASSED (${RANK_SIZE} ranks)"
else
    echo "all_reduce test FAILED: exit=$FINAL_RET"
fi

echo "============================================"

exit "$FINAL_RET"
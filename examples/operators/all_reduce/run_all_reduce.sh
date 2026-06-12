#!/bin/bash
# Usage: ./run_all_reduce.sh [deviceId0] [deviceId1] [rankSize]
# 默认: deviceId0=10, deviceId1=12, rankSize=2
set -euo pipefail

DEVICE0=${1:-10}
DEVICE1=${2:-12}
RANK_SIZE=${3:-2}

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${SCRIPT_DIR}/../../../"

source set_env.sh
source /home/l00586294/shmem/install/set_env.sh

EXE=./build/examples/operators/all_reduce_exe
export MEGA_KERNEL_HOME="${MEGA_KERNEL_HOME:-$(pwd)/output}"

echo "=== Launching all_reduce: dev0=${DEVICE0} dev1=${DEVICE1} rankSize=${RANK_SIZE} ==="

$EXE $DEVICE0 0 $RANK_SIZE &
PID0=$!
$EXE $DEVICE1 1 $RANK_SIZE &
PID1=$!

echo "pid0 + $PID0"
echo "pid1 + $PID1"
wait $PID0
RET0=$?
wait $PID1
RET1=$?

$EXE $DEVICE0 0 $RANK_SIZE &
PID0=$!
$EXE $DEVICE1 1 $RANK_SIZE &
PID1=$!
echo "pid0 + $PID0"
echo "pid1 + $PID1"
wait $PID0
RET0=$?
wait $PID1
RET1=$?

$EXE $DEVICE0 0 $RANK_SIZE &
PID0=$!
$EXE $DEVICE1 1 $RANK_SIZE &
PID1=$!
echo "pid0 + $PID0"
echo "pid1 + $PID1"
wait $PID0
RET0=$?
wait $PID1
RET1=$?

$EXE $DEVICE0 0 $RANK_SIZE &
PID0=$!
$EXE $DEVICE1 1 $RANK_SIZE &
PID1=$!
echo "pid0 + $PID0"
echo "pid1 + $PID1"
wait $PID0
RET0=$?
wait $PID1
RET1=$?

$EXE $DEVICE0 0 $RANK_SIZE &
PID0=$!
$EXE $DEVICE1 1 $RANK_SIZE &
PID1=$!
echo "pid0 + $PID0"
echo "pid1 + $PID1"
wait $PID0
RET0=$?
wait $PID1
RET1=$?

$EXE $DEVICE0 0 $RANK_SIZE &
PID0=$!
$EXE $DEVICE1 1 $RANK_SIZE &
PID1=$!

echo "pid0 + $PID0"
echo "pid1 + $PID1"
wait $PID0
RET0=$?
wait $PID1
RET1=$?

$EXE $DEVICE0 0 $RANK_SIZE &
PID0=$!
$EXE $DEVICE1 1 $RANK_SIZE &
PID1=$!
echo "pid0 + $PID0"
echo "pid1 + $PID1"
wait $PID0
RET0=$?
wait $PID1
RET1=$?

$EXE $DEVICE0 0 $RANK_SIZE &
PID0=$!
$EXE $DEVICE1 1 $RANK_SIZE &
PID1=$!
echo "pid0 + $PID0"
echo "pid1 + $PID1"
wait $PID0
RET0=$?
wait $PID1
RET1=$?

$EXE $DEVICE0 0 $RANK_SIZE &
PID0=$!
$EXE $DEVICE1 1 $RANK_SIZE &
PID1=$!
echo "pid0 + $PID0"
echo "pid1 + $PID1"
wait $PID0
RET0=$?
wait $PID1
RET1=$?

$EXE $DEVICE0 0 $RANK_SIZE &
PID0=$!
$EXE $DEVICE1 1 $RANK_SIZE &
PID1=$!
echo "pid0 + $PID0"
echo "pid1 + $PID1"
wait $PID0
RET0=$?
wait $PID1
RET1=$?

echo ""
echo "============================================"
if [ $RET0 -eq 0 ] && [ $RET1 -eq 0 ]; then
    echo "ALL all_reduce tests PASSED"
else
    echo "FAILED: rank0 exit=$RET0 rank1 exit=$RET1"
fi
echo "============================================"

exit $((RET0 + RET1))

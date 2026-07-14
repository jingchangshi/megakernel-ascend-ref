#!/bin/bash
set -euo pipefail

# =============================================================================
# blade/runtime E2E Benchmark Runner — Phase 2 (TC-E1~E5, TC-R2)
#
# Compiles and runs tests/performance/bench_e2e.cpp on an Ascend device.
# Requires: full MegaKernel build (libmega.so, mk_operators, print_callback.so)
#
# Prerequisites:
#   1. source Ascend toolkit env
#   2. cmake -S . -B build && cmake --build build -j
#   3. export MEGA_KERNEL_HOME=$(pwd)/output
#
# Usage:
#   ./tests/performance/run_bench_e2e.sh --mode=e1           # TC-E1 tile scalability
#   ./tests/performance/run_bench_e2e.sh --mode=e2           # TC-E2 AICore scalability
#   ./tests/performance/run_bench_e2e.sh --mode=e3           # TC-E3 AICPU thread scalability
#   ./tests/performance/run_bench_e2e.sh --mode=e4           # TC-E4 op pipeline efficiency
#   ./tests/performance/run_bench_e2e.sh --mode=e5           # TC-E5 cold/hot path comparison
#   ./tests/performance/run_bench_e2e.sh --mode=r2 --save-baseline=base.json
#   ./tests/performance/run_bench_e2e.sh --mode=r2 --compare-baseline=base.json
#   ./tests/performance/run_bench_e2e.sh --build-only        # Compile only, skip execution
# =============================================================================

BUILD_ONLY=0
PASSTHROUGH_ARGS=()
for arg in "$@"; do
    if [ "$arg" = "--build-only" ]; then
        BUILD_ONLY=1
    else
        PASSTHROUGH_ARGS+=("$arg")
    fi
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
source "${ASCEND_TOOLKIT_HOME}/set_env.sh" 2>/dev/null || true

MEGA_KERNEL_HOME="${MEGA_KERNEL_HOME:-${PROJECT_DIR}/output}"
export MEGA_KERNEL_HOME

# Ensure the project is built with matmul kernels (MK_SKIP_CATLASS=0)
if [ ! -f "${MEGA_KERNEL_HOME}/examples/operators/matmul/matmul.o" ]; then
    echo "Matmul kernel object not found, building project with MK_SKIP_CATLASS=0 ..."
    cd "${PROJECT_DIR}"
    MK_SKIP_CATLASS=0 MK_SKIP_SHMEM=1 bash build.sh
    cd - > /dev/null
fi

TOOLKIT="${ASCEND_TOOLKIT_HOME}"
OUTPUT_BIN="/tmp/bench_e2e"

# Include paths (same as examples/operators/CMakeLists.txt mk_add_example)
INCLUDES=(
    -I${PROJECT_DIR}/blade/builder/include
    -I${PROJECT_DIR}/blade/runtime/include
    -I${PROJECT_DIR}/examples/callbacks
    -I${PROJECT_DIR}/examples/operators/matmul/register
    -I${TOOLKIT}
    -I${TOOLKIT}/aarch64-linux/include
    -I${TOOLKIT}/tools/tikicpulib/lib/include
    -I${TOOLKIT}/aarch64-linux/include/experiment/msprof
    -I${TOOLKIT}/aarch64-linux/include/aclnn/opdev
    -I${TOOLKIT}/aarch64-linux/include/aclnn
    -I${TOOLKIT}/compiler/tikcpp/tikcfw
    -I${TOOLKIT}/acllib/include
    -I${TOOLKIT}/compiler/tikcpp/tikcfw/impl
    -I${TOOLKIT}/compiler/tikcpp/tikcfw/interface
    -I${TOOLKIT}/aarch64-linux/pkg_inc
    -I${TOOLKIT}/aarch64-linux/tikcpp/tikcfw
)

# Library paths
LIB_DIRS=(
    -L${TOOLKIT}/aarch64-linux/lib64
    -L${MEGA_KERNEL_HOME}/lib
    -L${PROJECT_DIR}/build/blade/builder/src
    -L${PROJECT_DIR}/build/blade/runtime
    -L${PROJECT_DIR}/build/examples/operators
)

RPATH="\$ORIGIN:${MEGA_KERNEL_HOME}/lib:${PROJECT_DIR}/build/blade/runtime/core"

echo "============================================"
echo " Compiling bench_e2e (Phase 2: TC-E1~E5, TC-R2)"
echo "============================================"
echo "Project:    ${PROJECT_DIR}"
echo "Toolkit:    ${TOOLKIT}"
echo "MK Home:    ${MEGA_KERNEL_HOME}"
echo "Output:     ${OUTPUT_BIN}"
echo ""

CCEC="${CCEC:-ccec}"
if ! command -v "${CCEC}" &>/dev/null; then
    CCEC="${TOOLKIT}/bin/ccec"
fi

REG_OBJ="/tmp/register_bench_matmul.o"
echo "Compiling register_bench_matmul.cpp with g++..."
g++ -O2 -std=c++17 -fPIC -c \
    "${INCLUDES[@]}" \
    tests/performance/register_bench_matmul.cpp \
    -o "${REG_OBJ}"

"${CCEC}" -O2 -xcce -std=c++17 \
    "${INCLUDES[@]}" \
    tests/performance/bench_e2e.cpp \
    -x none \
    "${REG_OBJ}" \
    "${LIB_DIRS[@]}" \
    -Wl,--disable-new-dtags \
    -Wl,-rpath,"${RPATH}" \
    -Wl,--whole-archive -lmk_operators -Wl,--no-whole-archive \
    -lmk_system_builder \
    -lascendcl -lruntime -lmega -lstdc++ -lnnopbase -lm \
    -lasrtc -lascendalog -lacl_rtc \
    -lascend_dump -lascendc_runtime \
    -o "${OUTPUT_BIN}"

if [ "${BUILD_ONLY}" = "1" ]; then
    echo ""
    echo "============================================"
    echo " Build-only mode: compilation succeeded"
    echo " Output: ${OUTPUT_BIN}"
    echo "============================================"
    exit 0
fi

echo ""
echo "============================================"
echo " Running E2E Benchmarks"
echo "============================================"
echo ""

export LD_LIBRARY_PATH="${MEGA_KERNEL_HOME}/lib:${MEGA_KERNEL_HOME}:${PROJECT_DIR}/build/blade/runtime/core:${PROJECT_DIR}/build/blade/runtime:${TOOLKIT}/aarch64-linux/lib64:${TOOLKIT}/lib64:${LD_LIBRARY_PATH:-}"

DEVICE_ID="${DEVICE_ID:-0}"
export DEVICE_ID

"${OUTPUT_BIN}" "${PASSTHROUGH_ARGS[@]}"
EXIT_CODE=$?

echo ""
echo "============================================"
echo " E2E Benchmark exit code: ${EXIT_CODE}"
echo "============================================"

exit ${EXIT_CODE}

#!/bin/bash
set -euo pipefail

# =============================================================================
# blade/runtime Performance Benchmark Runner — Phase 1 (TC-M1 ~ TC-M5)
#
# Compiles and runs tests/performance/bench_runtime.cpp on x86_64.
# Does NOT require Ascend hardware — pure software microbenchmarks.
#
# Usage:
#   ./tests/performance/run_bench_runtime.sh           # full run
#   ./tests/performance/run_bench_runtime.sh --quick   # 10x fewer iterations (fast smoke test)
# =============================================================================

# Detect Ascend toolkit (optional — only for include paths)
ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}"
if [ -d "${ASCEND_TOOLKIT_HOME}" ]; then
    source "${ASCEND_TOOLKIT_HOME}/set_env.sh" 2>/dev/null || true
    # Create symlinks for cross-compilation include paths (harmless on x86_64)
    [ ! -e "${ASCEND_TOOLKIT_HOME}/aarch64-linux" ] && ln -s x86_64-linux "${ASCEND_TOOLKIT_HOME}/aarch64-linux" 2>/dev/null || true
    [ ! -e "${ASCEND_TOOLKIT_HOME}/acllib" ] && ln -s . "${ASCEND_TOOLKIT_HOME}/acllib" 2>/dev/null || true
fi

# Resolve project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

TOOLKIT="${ASCEND_TOOLKIT_HOME}"

# Include paths — same as run_runtime_tests.sh
INCLUDES=(
    -I${PROJECT_DIR}/blade/builder/include
    -I${PROJECT_DIR}/blade/builder/include/common
    -I${PROJECT_DIR}/blade/runtime/include
)

# Add toolkit includes if available
if [ -d "${TOOLKIT}" ]; then
    INCLUDES+=(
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
        -I${TOOLKIT}/aarch64-linux/pkg_inc/runtime/runtime
    )
fi

OUTPUT_BIN="/tmp/bench_runtime"

echo "============================================"
echo " Compiling bench_runtime (Phase 1: TC-M1~M5)"
echo "============================================"
echo "Project: ${PROJECT_DIR}"
echo "Output:  ${OUTPUT_BIN}"
echo ""

g++ -O2 -std=c++17 -fPIE \
    "${INCLUDES[@]}" \
    -DENABLE_PLATFORM_A3 \
    tests/performance/bench_runtime.cpp \
    -lstdc++ -lm -lpthread \
    -o "${OUTPUT_BIN}"

echo ""
echo "============================================"
echo " Running Phase 1 Benchmarks"
echo "============================================"
echo ""

"${OUTPUT_BIN}" "$@"

EXIT_CODE=$?

echo ""
echo "============================================"
echo " Benchmark exit code: ${EXIT_CODE}"
echo "============================================"

exit ${EXIT_CODE}

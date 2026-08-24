#!/bin/bash
set -euo pipefail

# =============================================================================
# blade/runtime Profile Parser Runner — Phase 2 (TC-S1, TC-S2, TC-S3, TC-A3)
#
# Runs parse_profile.py to analyze AICPU/AICore profile data produced by
# ENABLE_PROFILE builds. Parses /tmp/raw_profile_*.data files.
#
# Prerequisites:
#   1. Build MegaKernel with -DENABLE_PROFILE -DPROFILE_FILTER_LEVEL=3
#   2. (For TC-A3) Also set -DENABLE_PROFILE_AICORE
#   3. Run a workload (e.g. matmul_exe) to generate profile data
#   4. Run this script to parse and report
#
# Usage:
#   ./tests/performance/run_profile_parse.sh                    # parse all tests
#   ./tests/performance/run_profile_parse.sh --test=s1          # TC-S1 only
#   ./tests/performance/run_profile_parse.sh --chrome=out.json  # + Chrome trace
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

AICPU_DIR="${AICPU_DIR:-/tmp}"
AICORE_DIR="${AICORE_DIR:-/tmp}"
MAP_DIR="${MAP_DIR:-${MEGA_OP_NAME_MAP_DIR:-${AICORE_DIR}}}"  # op_name_map_*.txt location
TRACE_DIR="${TRACE_DIR:-${AICORE_DIR}}"                        # mk_profile_*.json location
PYTHON="${PYTHON:-python3}"

echo "============================================"
echo " Profile Parser — Phase 2 (TC-S1/S2/S3/A3)"
echo "============================================"
echo "AICPU dir:  ${AICPU_DIR}"
echo "AICore dir: ${AICORE_DIR}"
echo "OpMap dir:  ${MAP_DIR}"
echo "Trace dir:  ${TRACE_DIR}"
echo ""

# Check for profile data files
AICPU_FILES=$(find "${AICPU_DIR}" -type f -name 'raw_profile_*.data' ! -name '*aicore*' 2>/dev/null | wc -l)
AICORE_FILES=$(find "${AICORE_DIR}" -type f -name 'raw_profile_aicore_*.data' 2>/dev/null | wc -l)

echo "Found AICPU profile files:  ${AICPU_FILES}"
echo "Found AICore profile files: ${AICORE_FILES}"

if [ "${AICPU_FILES}" -eq 0 ] && [ "${AICORE_FILES}" -eq 0 ]; then
    echo ""
    echo "[ERROR] No profile data found in ${AICPU_DIR}"
    echo ""
    echo "To generate profile data:"
    echo "  1. Build with profiling enabled:"
    echo "     cmake -S . -B build -DENABLE_PROFILE=ON -DPROFILE_FILTER_LEVEL=3"
    echo "     cmake --build build -j"
    echo "  2. (Optional) Enable AICore profiling for TC-A3:"
    echo "     Add -DENABLE_PROFILE_AICORE=ON to cmake"
    echo "  3. Run a workload:"
    echo "     export MEGA_KERNEL_HOME=\$(pwd)/output"
    echo "     export DEVICE_ID=0"
    echo "     ./build/examples/operators/matmul_exe"
    echo "  4. Re-run this script"
    exit 1
fi

echo ""
echo "============================================"
echo " Parsing profile data"
echo "============================================"
echo ""

"${PYTHON}" "${SCRIPT_DIR}/parse_profile.py" \
    --aicpu-dir "${AICPU_DIR}" \
    --aicore-dir "${AICORE_DIR}" \
    --map-dir "${MAP_DIR}" \
    --trace-dir "${TRACE_DIR}" \
    "$@"

EXIT_CODE=$?

echo ""
echo "============================================"
echo " Profile parsing exit code: ${EXIT_CODE}"
echo "============================================"

exit ${EXIT_CODE}

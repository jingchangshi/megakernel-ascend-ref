#!/usr/bin/env bash
# Source the A3 development environment before invoking this script.
set -euo pipefail
repo_dir=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo_dir"
[[ ${ENABLE_PLATFORM_A3:-OFF} == ON ]] || { echo 'Source the A3 environment first' >&2; exit 1; }
export ENABLE_PRE_DISPATCH="${ENABLE_PRE_DISPATCH:-ON}"
cmake -S . -B build -DAICORE_ARCH:STRING=c220
cmake --build build --target static_schedule_smoke ascendmk_rt -j "${MK_BUILD_JOBS:-8}"
cp build/blade/runtime/libmega.so output/lib/
cp build/blade/builder/python/ascendmk_rt*.so build/blade/builder/python/libbuildGraph.so output/lib/
timeout "${MK_TEST_TIMEOUT:-180}" ./build/examples/operators/static_schedule_smoke
PYTHONPATH="$repo_dir/output/lib:${PYTHONPATH:-}" \
    timeout "${MK_TEST_TIMEOUT:-180}" python3 -u tests/integration/test_static_session.py

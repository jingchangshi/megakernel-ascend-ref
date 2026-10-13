#!/usr/bin/env bash
# Source the CANN/SHMEM environment first; pass A3 or A5 as the argument.
set -euo pipefail
repo_dir=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo_dir"
case "${1:-A3}" in
    A3) export ENABLE_PLATFORM_A3=ON ENABLE_PLATFORM_A5=OFF; arch=c220 ;;
    A5) export ENABLE_PLATFORM_A3=OFF ENABLE_PLATFORM_A5=ON; arch=c310 ;;
    *) echo 'Usage: run_static.sh A3|A5' >&2; exit 1 ;;
esac
export ENABLE_PRE_DISPATCH="${ENABLE_PRE_DISPATCH:-ON}"
cmake -S . -B build -DAICORE_ARCH:STRING="$arch"
cmake --build build --target static_schedule_smoke ascendmk_rt -j "${MK_BUILD_JOBS:-8}"
cp build/blade/runtime/libmega.so output/lib/
cp build/blade/builder/python/ascendmk_rt*.so build/blade/builder/python/libbuildGraph.so output/lib/
timeout "${MK_TEST_TIMEOUT:-180}" ./build/examples/operators/static_schedule_smoke
PYTHONPATH="$repo_dir/python:$repo_dir/output/lib:${PYTHONPATH:-}" \
    timeout "${MK_TEST_TIMEOUT:-180}" python3 -u tests/integration/test_static_session.py

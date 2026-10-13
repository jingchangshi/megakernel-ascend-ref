#!/usr/bin/env bash
# Run inside xp_mk. Modes: bench, static-profile, msprof-static, msprof-dynamic.
set -euo pipefail
script_dir=$(cd "$(dirname "$0")" && pwd)
cd "$script_dir/../../.."
repo_dir=$PWD
set +u
source "${MK_DEV_ENV:-/home/x00464572/megakernel_dev/env.sh}" >/dev/null
set -euo pipefail
export DEVICE_ID="${BENCH_DEVICE:-12}" NPU_ID=$(( ${BENCH_DEVICE:-12} / 2 ))
export BENCHMARK_ONLY=1 ENABLE_PROFILE=OFF ENABLE_PROFILE_AICORE=OFF
run_dir="${BENCH_RUN_DIR:-$PWD/logs/qwen3_perf/$(date -u +%Y%m%d_%H%M%S)_$$}"
mkdir -p "$run_dir"
[[ ! -e "$run_dir/run.log" ]] || { echo "Run directory already contains results: $run_dir" >&2; exit 2; }
export BENCH_OUTPUT="$run_dir/benchmark.json"
mode=${1:-bench}
case "$mode" in
    bench)
        python3 -u "$script_dir/test_forward.py" 2>&1 | tee "$run_dir/run.log"
        ;;
    static-profile)
        export SCHEDULING_MODE=static BENCH_WARMUP=1 BENCH_ITERS=2 BENCH_ROUNDS=1
        export ENABLE_PROFILE=ON ENABLE_PROFILE_AICORE=ON PROFILE_FILTER_LEVEL=1
        cd "$run_dir"
        python3 -u "$script_dir/test_forward.py" 2>&1 | tee "$run_dir/run.log"
        python3 "$repo_dir/tools/profile/static_to_json.py" "$run_dir/static_profile"
        python3 - "$BENCH_OUTPUT" "$run_dir/host" <<'PYTRACE'
import json, pathlib, shutil, sys
result = json.loads(pathlib.Path(sys.argv[1]).read_text())
source = pathlib.Path(f"/tmp/raw_host_profile_{result['config']['process_id']}.data")
target = pathlib.Path(sys.argv[2])
target.mkdir(parents=True, exist_ok=True)
shutil.copy2(source, target / source.name)
PYTRACE
        python3 "$repo_dir/tools/profile/host_to_json.py" --data_path "$run_dir/host"
        ;;
    msprof-static|msprof-dynamic)
        export SCHEDULING_MODE="${mode#msprof-}" BENCH_WARMUP=1 BENCH_ITERS=2 BENCH_ROUNDS=1
        msprof --output="$run_dir/msprof" --aic-metrics=PipeUtilization \
            --runtime-api=on --aicpu=on --task-time=on \
            --application="python3 -u $script_dir/test_forward.py" 2>&1 | tee "$run_dir/run.log"
        found=0
        for collected in "$run_dir/msprof"/PROF_*; do
            [[ -d "$collected" ]] || continue
            found=1
            msprof --export=on --output="$collected"
        done
        [[ $found == 1 ]] || { echo 'No msprof collection directory found' >&2; exit 2; }
        [[ -s "$BENCH_OUTPUT" ]] || { echo 'The profiled application did not complete; inspect run.log' >&2; exit 3; }
        ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
echo "RESULTS: $run_dir"

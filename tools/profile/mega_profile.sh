#!/bin/bash
# Collect and convert MegaKernel profile dumps without overwriting prior runs.
# Capture:   mega_profile.sh --platform A5 [--devices 0,1,2,3] [--run-id ID]
# Offline:   mega_profile.sh --platform A5 --dump-dir DIR [--dump-dir DIR ...]
# Options:   [--output-dir DIR] [--op-log FILE|DIR | --op-names CSV]
#
# Defaults:  --devices 0, --run-id mk_<UTC_TIMESTAMP>
# When --op-log is omitted, the script defaults to the tools/profile directory
# and auto-detects dag_nodes_target.txt / dag_nodes_draft.txt written by the
# Python runtime.  Directory mode produces model-aware JSON that distinguishes
# TARGET and DRAFT (MTP) operators in the trace via T_/D_ name prefixes.
#
# Compatible: mega_profile.sh <A3|A5> <dump_dir> <op_log> [op_names]
set -euo pipefail

readonly CUR_DIR="$(cd "$(dirname "$0")" && pwd)"
readonly PROJECT_DIR="$(cd "${CUR_DIR}/../.." && pwd)"
PLATFORM=""; OUTPUT_ROOT="${CUR_DIR}/data"; RUN_ID=""; OP_LOG=""; OP_NAMES=""
# Default msnpureport path; overridden by $MSNPUREPORT env var or --msnpureport.
DEFAULT_MSNPUREPORT="/usr/local/Ascend/driver/tools/msnpureport"
REPORT_TOOL="${MSNPUREPORT:-$DEFAULT_MSNPUREPORT}"
# Container detection: check /.dockerenv (Docker) or /run/.containerenv (Podman)
# or cgroup markers.  Inside a container msnpureport needs --docker; outside it
# does not.  Explicit --docker/--no-docker or $MSNPUREPORT_DOCKER overrides this.
_is_container() {
    [[ -f /.dockerenv ]] && return 0
    [[ -f /run/.containerenv ]] && return 0
    if [[ -r /proc/1/cgroup ]]; then
        grep -qaE 'docker|containerd|lxc|kubepods' /proc/1/cgroup 2>/dev/null && return 0
    fi
    return 1
}
if _is_container; then
    REPORT_DOCKER="${MSNPUREPORT_DOCKER:-1}"
else
    REPORT_DOCKER="${MSNPUREPORT_DOCKER:-0}"
fi
declare -a DUMP_DIRS=()
declare -a DEVICES=()
# Defaults: --platform A5, --devices 0, --run-id auto-generated from UTC timestamp.
DEFAULT_DEVICE=0
DEFAULT_PLATFORM="A5"

usage() { sed -n '2,5p' "$0" | sed 's/^# *//'; }
if [[ $# -gt 0 && "$1" != -* ]]; then
    PLATFORM="${1:-}"; DUMP_DIRS+=("${2:-}"); OP_LOG="${3:-}"; OP_NAMES="${4:-}"
    shift "$#"
fi
while [[ $# -gt 0 ]]; do
    case "$1" in
        --platform) PLATFORM="${2:?--platform requires A3 or A5}"; shift 2 ;;
        --dump-dir) DUMP_DIRS+=("${2:?--dump-dir requires a path}"); shift 2 ;;
        --devices) IFS=',' read -r -a DEVICES <<< "${2:?--devices requires comma-separated IDs}"; shift 2 ;;
        --device) DEVICES+=("${2:?--device requires an ID}"); shift 2 ;;
        --output-dir) OUTPUT_ROOT="${2:?--output-dir requires a path}"; shift 2 ;;
        --run-id) RUN_ID="${2:?--run-id requires a value}"; shift 2 ;;
        --op-log) OP_LOG="${2:?--op-log requires a path}"; shift 2 ;;
        --op-names) OP_NAMES="${2:?--op-names requires CSV names}"; shift 2 ;;
        --msnpureport) REPORT_TOOL="${2:?--msnpureport requires a path}"; shift 2 ;;
        --docker) REPORT_DOCKER=1; shift ;;
        --no-docker) REPORT_DOCKER=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

PLATFORM="${PLATFORM:-$DEFAULT_PLATFORM}"
PLATFORM="${PLATFORM^^}"
[[ "$PLATFORM" == A3 || "$PLATFORM" == A5 ]] || { echo "ERROR: --platform must be A3 or A5" >&2; exit 2; }
# Default to device 0 when neither --devices nor --dump-dir was given.
if [[ ${#DUMP_DIRS[@]} -eq 0 && ${#DEVICES[@]} -eq 0 ]]; then
    echo "INFO: no --devices/--dump-dir specified; defaulting to --devices ${DEFAULT_DEVICE}"
    DEVICES+=("$DEFAULT_DEVICE")
fi
if [[ -z "$OP_NAMES" ]]; then
    # Default op-log to the tools/profile directory where DAG nodes dump
    # files (dag_nodes_target.txt, dag_nodes_draft.txt) are written by the
    # Python runtime (Glm52MegaKernel / Glm52MTPGraphRunner).
    if [[ -z "$OP_LOG" ]]; then
        if [[ -f "${CUR_DIR}/dag_nodes_target.txt" || -f "${CUR_DIR}/dag_nodes_draft.txt" ]]; then
            OP_LOG="${CUR_DIR}"
            echo "INFO: using default DAG nodes dump directory: ${OP_LOG}"
        fi
    fi
    if [[ -n "$OP_LOG" ]]; then
        if [[ -d "$OP_LOG" || -f "$OP_LOG" ]]; then
            OP_NAMES="$(python3 "${CUR_DIR}/get_opname.py" "$OP_LOG")"
        else
            echo "ERROR: op log path not found: $OP_LOG" >&2; exit 2
        fi
    else
        echo "WARN: no --op-log/--op-names; AICore operators will use numeric IDs" >&2
    fi
fi
# Auto-generate run-id from UTC timestamp when not specified by the user.
# Example: mk_20260929T094014Z → data/mk_20260929T094014Z/
RUN_ID="${RUN_ID:-mk_$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "ERROR: invalid --run-id" >&2; exit 2; }
TRACE_TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"

RUN_DIR="${OUTPUT_ROOT%/}/${RUN_ID}"
if [[ -e "$RUN_DIR" ]]; then
    echo "ERROR: run directory already exists: ${RUN_DIR}" >&2
    echo "Choose another --run-id; existing profile data is never overwritten." >&2
    exit 3
fi
mkdir -p "${RUN_DIR}/raw" "${RUN_DIR}/trace" "${RUN_DIR}/reports"

if [[ ${#DEVICES[@]} -gt 0 ]]; then
    if [[ -z "$REPORT_TOOL" ]]; then REPORT_TOOL="$(command -v msnpureport 2>/dev/null || true)"; fi
    [[ -n "$REPORT_TOOL" && -x "$REPORT_TOOL" ]] || {
        echo "ERROR: msnpureport not found; set --msnpureport or MSNPUREPORT" >&2; exit 5;
    }
    report_args=(report)
    [[ "$REPORT_DOCKER" == 1 ]] && report_args+=(--docker)
    declare -a report_pids=()
    declare -a report_devices=()
    for device in "${DEVICES[@]}"; do
        [[ "$device" =~ ^[0-9]+$ ]] || { echo "ERROR: invalid device ID: $device" >&2; exit 2; }
        capture_dir="${RUN_DIR}/capture/device${device}"
        mkdir -p "$capture_dir"
        echo "Capturing profile data from device ${device} ..."
        (
            cd "$capture_dir"
            "$REPORT_TOOL" "${report_args[@]}" -d "$device"
        ) >"${capture_dir}/msnpureport.stdout.log" 2>"${capture_dir}/msnpureport.stderr.log" &
        report_pids+=("$!"); report_devices+=("$device")
    done
    capture_failed=0
    for i in "${!report_pids[@]}"; do
        if ! wait "${report_pids[$i]}"; then
            echo "ERROR: device ${report_devices[$i]} capture failed; see capture/device${report_devices[$i]}/msnpureport.stderr.log" >&2
            capture_failed=1
        fi
    done
    [[ $capture_failed -eq 0 ]] || exit 6
    DUMP_DIRS+=("${RUN_DIR}/capture")
fi

declare -a SOURCES=()
for dump_dir in "${DUMP_DIRS[@]}"; do
    [[ -d "$dump_dir" ]] || { echo "ERROR: dump directory not found: $dump_dir" >&2; exit 2; }
    # A structured host capture is collected as one worker tree so relative
    # metadata links continue to point to raw/aicore and raw/aicpu files.
    while IFS= read -r d; do
        if [[ "$d" == */metadata ]]; then SOURCES+=("${d%/metadata}"); fi
    done < <(find "$dump_dir" -type f \( -name 'profile_dynamic_*.json' -o -name 'profile_static_*.json' \) -printf '%h\n' | sort -u)
    # aicpu_manager.cpp writes profiling data below /var/log/npu/slog/debug.
    # Keep recursive discovery for dumps produced by older device-<id> layouts.
    while IFS= read -r d; do
        if [[ "$d" == */raw/aicore || "$d" == */raw/aicpu || "$d" == */raw/host ]]; then
            [[ -d "${d%/raw/*}/metadata" ]] && continue
        fi
        SOURCES+=("$d")
    done < <(
        find "$dump_dir" -type f \
            \( -name 'raw_profile_*.data' -o -name 'raw_profile_aicore_*.data' \
               -o -name 'raw_host_profile*.data' \) \
            -printf '%h\n' | sort -u
    )
done
[[ ${#SOURCES[@]} -gt 0 ]] || {
    echo "ERROR: no profile data found under dump directories; expected hisi_logs/raw_profile_*.data" >&2
    exit 2
}

declare -A USED_LABELS=()
declare -A COLLECTED_LABELS=()
declare -A SEEN_SOURCES=()
device_count=0; raw_count=0
for source_dir in "${SOURCES[@]}"; do
    [[ -n "${SEEN_SOURCES[$source_dir]:-}" ]] && continue
    SEEN_SOURCES[$source_dir]=1
    parent="$(basename "$(dirname "$source_dir")")"
    if [[ "$source_dir" =~ /device[_-]([0-9]+)(/|$) ]]; then
        label="device${BASH_REMATCH[1]}"
    elif [[ "$source_dir" =~ /(device[0-9]+)(/|$) ]]; then
        label="${BASH_REMATCH[1]}"
    else
        label="${parent//[^A-Za-z0-9._-]/_}"
    fi
    [[ -n "$label" && "$label" != . ]] || label="device_${device_count}"
    [[ -z "${USED_LABELS[$label]:-}" ]] || label="${label}_${device_count}"
    USED_LABELS[$label]=1
    device_dir="${RUN_DIR}/raw/${label}"; mkdir -p "$device_dir"
    copied=0
    if [[ -d "${source_dir}/metadata" ]]; then
        cp -pR "${source_dir}/metadata" "$device_dir/"
        if [[ -d "${source_dir}/raw" ]]; then cp -pR "${source_dir}/raw" "$device_dir/"; fi
        copied=$(find "$device_dir" -type f | wc -l)
        raw_count=$((raw_count + copied))
    else
        while IFS= read -r file; do
            cp -p "$file" "$device_dir/"
            copied=$((copied + 1)); raw_count=$((raw_count + 1))
        done < <(find "$source_dir" -maxdepth 1 -type f \( -name 'raw_profile*.data' -o -name 'raw_host_profile*.data' -o -name 'op_name_map_*.txt' -o -name 'profile_dynamic_*.json' -o -name 'profile_static_*.json' -o -name 'dynamic_ops_*.txt' -o -name 'static_ops_*.txt' -o -name 'dynamic_clock_*.txt' -o -name 'static_clock_*.txt' \) | sort)
    fi
    if [[ $copied -eq 0 ]]; then rmdir "$device_dir"; continue; fi

    trace_file="${RUN_DIR}/trace/mk_profile_${label}_${TRACE_TIMESTAMP}.json"
    args=(--data_path "$device_dir" --platform "$PLATFORM" --output "$trace_file"
          --source-label "$label" --pid-offset "$((device_count * 10000))")
    if [[ -n "$OP_NAMES" ]]; then
        if [[ "$OP_NAMES" == \{* ]]; then
            # JSON output from get_opname.py directory mode (model-aware target/draft)
            args+=(--op_names_json "$OP_NAMES")
        else
            # CSV output (backward compatible flat op-name list)
            args+=(--op_names "$OP_NAMES")
        fi
    fi
    python3 "${CUR_DIR}/to_json.py" "${args[@]}"
    if compgen -G "${device_dir}/raw_host_profile*.data" >/dev/null; then
        python3 "${CUR_DIR}/host_to_json.py" --data_path "$device_dir" --analyze > "${RUN_DIR}/reports/host_${label}.txt"
    fi
    echo "Collected ${copied} file(s): ${source_dir} -> raw/${label}"
    COLLECTED_LABELS[$label]=1
    device_count=$((device_count + 1))
done
[[ $raw_count -gt 0 ]] || { echo "ERROR: no profile data files found" >&2; exit 4; }
if [[ ${#DEVICES[@]} -gt 0 ]]; then
    declare -a missing_devices=()
    for device in "${DEVICES[@]}"; do
        [[ -n "${COLLECTED_LABELS[device${device}]:-}" ]] || missing_devices+=("$device")
    done
    if [[ ${#missing_devices[@]} -gt 0 ]]; then
        echo "ERROR: profile data missing for requested device(s): ${missing_devices[*]}" >&2
        exit 4
    fi
fi

python3 - "$RUN_DIR" "$RUN_ID" "$PLATFORM" "$device_count" "$raw_count" "${DUMP_DIRS[@]}" <<'PY'
import json, pathlib, sys
run_dir, run_id, platform, devices, files, *sources = sys.argv[1:]
manifest = {"schema_version": 1, "run_id": run_id, "platform": platform,
            "device_count": int(devices), "raw_file_count": int(files),
            "source_dump_dirs": sources,
            "layout": {"raw": "raw/<device>", "trace": "trace", "reports": "reports"}}
pathlib.Path(run_dir, "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
AICPU_DIR="${RUN_DIR}/raw" AICORE_DIR="${RUN_DIR}/raw" \
MAP_DIR="${RUN_DIR}/raw" TRACE_DIR="${RUN_DIR}/trace" \
bash "${PROJECT_DIR}/tests/performance/run_profile_parse.sh" \
    --chrome="${RUN_DIR}/reports/combined.json" \
    >"${RUN_DIR}/reports/profile_summary.txt"
echo "Profile run saved without overwrite: ${RUN_DIR}"
echo "Manifest: ${RUN_DIR}/manifest.json"
echo "Combined trace: ${RUN_DIR}/reports/combined.json"
echo "Summary: ${RUN_DIR}/reports/profile_summary.txt"

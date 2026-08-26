#!/bin/bash
# Pull msnpureport logs into a distinct directory for every physical device.
# This can be run from another terminal while test_forward.py is hung.

set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
LOG_ROOT="${DEVICE_LOG_DIR:-$SCRIPT_DIR/../../../logs/glm_5_2/$RUN_ID/device}"
REPORT_TOOL="${MSNPUREPORT:-$(command -v msnpureport 2>/dev/null || true)}"
REPORT_DOCKER_ARG=()
if [[ "${MSNPUREPORT_DOCKER:-1}" == "1" ]]; then
    REPORT_DOCKER_ARG=(--docker)
fi

if [[ -z "$REPORT_TOOL" && -x /mnt/share/l00586294/Ascend/driver/tools/msnpureport ]]; then
    REPORT_TOOL=/mnt/share/l00586294/Ascend/driver/tools/msnpureport
fi
if [[ -z "$REPORT_TOOL" || ! -x "$REPORT_TOOL" ]]; then
    echo "[device-log] msnpureport not found; set MSNPUREPORT to its full path" >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then
    set -- 0 1 2 3 4 5 6 7
fi

mkdir -p "$LOG_ROOT"
echo "[device-log] destination: $LOG_ROOT"

FAILED=0
PIDS=()
DEVS=()
for dev in "$@"; do
    dev_dir="$LOG_ROOT/device${dev}"
    mkdir -p "$dev_dir"
    echo "[device-log] collecting physical device $dev ..."
    # msnpureport uses fixed names beneath its current directory.  A separate
    # cwd per device prevents reports from different cards overwriting.
    (
        cd "$dev_dir" || exit 1
        "$REPORT_TOOL" report "${REPORT_DOCKER_ARG[@]}" -d "$dev"
    ) >"$dev_dir/msnpureport.stdout.log" 2>"$dev_dir/msnpureport.stderr.log" &
    PIDS+=("$!")
    DEVS+=("$dev")
done

# All reports start together so the per-device tails represent the same hang
# window.  Their separate working directories still prevent fixed-name files
# from overwriting one another.
for i in "${!PIDS[@]}"; do
    if ! wait "${PIDS[$i]}"; then
        dev="${DEVS[$i]}"
        dev_dir="$LOG_ROOT/device${dev}"
        echo "[device-log] device $dev failed; see $dev_dir/msnpureport.stderr.log" >&2
        FAILED=1
    fi
done

echo "[device-log] finished: $LOG_ROOT"
exit "$FAILED"

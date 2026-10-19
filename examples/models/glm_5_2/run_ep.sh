#!/usr/bin/env bash
# GLM5.2 EP x TP1 synthetic forward. Usage: bash run_ep.sh [device0 device1 ...]
# Defaults: devices 0,1; 10 layers; 5 iterations. Override NUM_LAYERS/ITERATIONS if needed.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -gt 0 ]]; then
    devices=("$@")
else
    devices=(0 1)
fi
case ${#devices[@]} in
    2|4|8) ;;
    *) echo "EP requires 2, 4 or 8 distinct NPU device IDs" >&2; exit 2 ;;
esac
seen=","
for device in "${devices[@]}"; do
    if [[ ! "$device" =~ ^[0-9]+$ || "$seen" == *",$device,"* ]]; then
        echo "Invalid or duplicate NPU device ID: $device" >&2
        exit 2
    fi
    seen+="$device,"
done
device_ids="$(IFS=,; echo "${devices[*]}")"
PYTHON_BIN="${PYTHON_BIN:-python}"
cd "$SCRIPT_DIR/../../.."
echo "[run_ep] EP${#devices[@]} x TP1; devices=$device_ids; layers=${NUM_LAYERS:-10}; iterations=${ITERATIONS:-5}; weights=synthetic"
env -u ASCEND_RT_VISIBLE_DEVICES _MK_EP_DEVICE_IDS="$device_ids" "$PYTHON_BIN" -u -m torch.distributed.run --standalone --nproc-per-node="${#devices[@]}" --max-restarts=0 examples/models/glm_5_2/run_forward_ep.py --ep_size "${#devices[@]}" --tp_size 1 --weights synthetic --num_layers "${NUM_LAYERS:-10}" --iterations "${ITERATIONS:-5}"
echo "[run_ep] PASS: all EP ranks completed (execution smoke only)"

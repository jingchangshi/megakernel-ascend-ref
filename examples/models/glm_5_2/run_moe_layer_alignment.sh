#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MEGAKERNEL_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: $0 NATIVE_STEP_DIR MODEL_PATH [OUTPUT_DIR]" >&2
  exit 2
fi

NATIVE_STEP_DIR="$1"
MODEL_PATH="$2"
OUTPUT_DIR="${3:-${SCRIPT_DIR}/moe_layer_alignment}"

export PYTHONPATH="${MEGAKERNEL_ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-lo}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export ASCEND_LAUNCH_BLOCKING="${ASCEND_LAUNCH_BLOCKING:-1}"

python "${SCRIPT_DIR}/align_moe_layer.py" \
  --native-dump-dir "${NATIVE_STEP_DIR}" \
  --model-path "${MODEL_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  --layer "${MOE_LAYER:-3}" \
  --tp-size "${TP_SIZE:-1}" \
  --rank "${RANK:-0}" \
  --device-id "${DEVICE_ID:-0}" \
  --master-addr "${MASTER_ADDR:-127.0.0.1}" \
  --master-port "${MASTER_PORT:-4046}" \
  --cosine-threshold "${COSINE_THRESHOLD:-0.9999}" \
  --rel-l2-threshold "${REL_L2_THRESHOLD:-0.003}"

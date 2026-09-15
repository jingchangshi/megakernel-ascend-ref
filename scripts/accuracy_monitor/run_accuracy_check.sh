#!/usr/bin/env bash
#
# Convenience wrapper for accuracy_monitor.py.
# Can be used directly in CI/perf pipelines.
#
# Examples:
#   bash run_accuracy_check.sh --all
#   bash run_accuracy_check.sh --golden-only
#   bash run_accuracy_check.sh --gsm8k-only --gsm8k-data-path ./gsm8k.jsonl --sglang-dir ../sglang
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/accuracy_monitor.py"

HOST="127.0.0.1"
PORT="18333"

GOLDEN_ONLY=0
GSM8K_ONLY=0
LOGPROBS_ONLY=0
RUN_ALL=1

GSM8K_DATA_PATH=""
SGLANG_DIR=""
THRESHOLD_ACCURACY="0.85"
NUM_QUESTIONS="10"

# Parse shell-style arguments and build the equivalent Python arguments.
while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --golden-only)
      GOLDEN_ONLY=1
      RUN_ALL=0
      shift
      ;;
    --gsm8k-only)
      GSM8K_ONLY=1
      RUN_ALL=0
      shift
      ;;
    --logprobs-only)
      LOGPROBS_ONLY=1
      RUN_ALL=0
      shift
      ;;
    --all)
      RUN_ALL=1
      shift
      ;;
    --gsm8k-data-path)
      GSM8K_DATA_PATH="$2"
      shift 2
      ;;
    --sglang-dir)
      SGLANG_DIR="$2"
      shift 2
      ;;
    --threshold-accuracy)
      THRESHOLD_ACCURACY="$2"
      shift 2
      ;;
    --num-questions)
      NUM_QUESTIONS="$2"
      shift 2
      ;;
    *)
      echo "Warning: unknown argument $1" >&2
      shift
      ;;
  esac
done

# Build Python command.
MODULE_FLAGS=()
if [[ $GOLDEN_ONLY -eq 1 ]]; then
  MODULE_FLAGS+=(--golden-check)
fi
if [[ $GSM8K_ONLY -eq 1 ]]; then
  MODULE_FLAGS+=(--gsm8k-check)
fi
if [[ $LOGPROBS_ONLY -eq 1 ]]; then
  MODULE_FLAGS+=(--logprobs-check)
fi
# If no module flag is given, accuracy_monitor.py defaults to running all modules.

cmd=(
  python3
  "${PYTHON_SCRIPT}"
  --host "${HOST}"
  --port "${PORT}"
  "${MODULE_FLAGS[@]}"
)

# Only pass optional arguments when the user provided them.
if [[ -n "${GSM8K_DATA_PATH}" ]]; then
  cmd+=(--gsm8k-data-path "${GSM8K_DATA_PATH}")
fi
if [[ -n "${SGLANG_DIR}" ]]; then
  cmd+=(--sglang-dir "${SGLANG_DIR}")
  export PYTHONPATH="${SGLANG_DIR}/python:${PYTHONPATH:-}"
fi
if [[ -n "${THRESHOLD_ACCURACY}" ]]; then
  cmd+=(--gsm8k-threshold "${THRESHOLD_ACCURACY}")
fi
if [[ -n "${NUM_QUESTIONS}" ]]; then
  cmd+=(--gsm8k-questions "${NUM_QUESTIONS}")
fi

echo "Running accuracy monitor..."
echo "  Command: ${cmd[*]}"

cd "${SCRIPT_DIR}"
if "${cmd[@]}"; then
  EXIT_CODE=0
else
  EXIT_CODE=$?
fi

echo ""
if [[ $EXIT_CODE -eq 0 ]]; then
  echo "Summary: PASSED"
else
  echo "Summary: FAILED (exit code ${EXIT_CODE})"
fi

exit ${EXIT_CODE}

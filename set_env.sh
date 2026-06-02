#!/bin/bash
# MegaKernel environment setup
# Usage: source set_env.sh
#
# Configures all required environment variables for building and testing.
# Override any variable before sourcing this script to use custom values.

# ── MEGA_KERNEL_HOME (build output directory, REQUIRED) ──────────────────────
# Points to the compiled output directory containing operators/, callbacks, bindings.
if [ -z "${MEGA_KERNEL_HOME}" ]; then
    # Auto-detect: <script_dir>/output
    MEGA_KERNEL_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/output"
    export MEGA_KERNEL_HOME
fi

# ── MEGA_KERNEL_DIR (project root, REQUIRED for no-KO mode) ──────────────────
export MEGA_KERNEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── CANN ──────────────────────────────────────────────────────────────────
CANN_DIR="${CANN_DIR:-/home/x00464572/Ascend/9.0.0/cann-9.0.0-beta.1}"
export CANN_DIR

if [ -f "${CANN_DIR}/set_env.sh" ]; then
    source "${CANN_DIR}/set_env.sh"
fi
export ASCEND_TOOLKIT_HOME="${CANN_DIR}"

# ── Shmem ─────────────────────────────────────────────────────────────────
SHMEM_DIR="${SHMEM_DIR:-/usr/local/Ascend/shmem/latest}"
if [ -f "${SHMEM_DIR}/set_env.sh" ]; then
    source "${SHMEM_DIR}/set_env.sh"
fi

# ── NPU / Device ──────────────────────────────────────────────────────────
export NPU_ID="${NPU_ID:-5}"
export DEVICE_ID="${DEVICE_ID:-10}"
export DEVICE_IP=192.168.1.$(echo 199-${DEVICE_ID} | bc -q)

# PROFILE  ──────────────────────────────────────────────────────────
# WARNING: DO NOT enable ENABLE_PROFILE / ENABLE_PROFILE_AICORE / ENABLE_PLATFORM_A3
# They add profSts to AicCtx, shifting cbHash offset → 507018 aicpu exception
export ENABLE_PROFILE=OFF
export ENABLE_PROFILE_AICORE=OFF
export ENABLE_PLATFORM_A3=ON

# ── Library path ──────────────────────────────────────────────────────────
export LD_LIBRARY_PATH="${MEGA_KERNEL_HOME}:${MEGA_KERNEL_HOME}/lib:${LD_LIBRARY_PATH}"

# ── Python path (compiled bindings) ──────────────────────────────────────
export PYTHONPATH="${MEGA_KERNEL_HOME}/examples/qwen3-30B:${PYTHONPATH}"

export MODEL_PATH=/home/l30075062/Qwen3-30B-A3B

echo "[set_env.sh] MEGA_KERNEL_HOME=${MEGA_KERNEL_HOME}"
echo "[set_env.sh] CANN_DIR=${CANN_DIR}"
echo "[set_env.sh] DEVICE_ID=${DEVICE_ID}  NPU_ID=${NPU_ID} DEVICE_IP=${DEVICE_IP}"

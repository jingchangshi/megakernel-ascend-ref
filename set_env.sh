#!/bin/bash
# MegaKernel environment setup
# Usage: source set_env.sh
#
# Configures shared environment variables for building, testing, and profiling.
# Build-only platform vars are in build.sh; install-only vars are in install.sh.
# Override any variable before sourcing this script to use custom values.

# ── Script directory ──────────────────────────────────────────────────────
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── MEGA_KERNEL_HOME (build output directory) ────────────────────────────
export MEGA_KERNEL_HOME="${_SCRIPT_DIR}/output"

# ── MEGA_KERNEL_DIR (project root) ───────────────────────────────────────
export MEGA_KERNEL_DIR="${_SCRIPT_DIR}"

# ── CANN ──────────────────────────────────────────────────────────────────
#CANN_DIR="/mnt/share/l00586294/Ascend/cann"
export CANN_DIR="${CANN_DIR:-/usr/local/Ascend/cann}"

# export CANN_DIR="${CANN_DIR:-/mnt/share/chouweizhong/cann/cann-9.1.0}"
# source /mnt/share/chouweizhong/shmem/install/set_env.sh


if [ -f "${CANN_DIR}/set_env.sh" ]; then
    source "${CANN_DIR}/set_env.sh"
fi
export ASCEND_TOOLKIT_HOME="${CANN_DIR}"
# export PATH="/home/w30065384/packages/examples/bin:/home/arm-gnu-toolchain-14.3.rel1-x86_64-aarch64-none-linux-gnu/bin/:${PATH}"

# ── Shmem ────────────────────────────────────────────────────────────────
SHMEM_HOME_PATH="${SHMEM_HOME_PATH:-/usr/local/Ascend/shmem/latest}"
if [ -f "${SHMEM_HOME_PATH}/set_env.sh" ]; then
    source "${SHMEM_HOME_PATH}/set_env.sh"
fi

# ── NPU / Device (runtime: C++ tests read DEVICE_ID, profile uses DEVICE_IP) ──
#export NPU_ID="${NPU_ID:-1}"
#export DEVICE_ID="${DEVICE_ID:-1}"

export NPU_ID=3
export DEVICE_ID=3

export DEVICE_IP=192.168.1.$((199 - DEVICE_ID))

# ── Routed MoE tiling ────────────────────────────────────────────────────
export MK_MOE_EXPERTS_PER_TILE="${MK_MOE_EXPERTS_PER_TILE:-2}"

# ── Runtime profiling ───────────────────────────────────────────────────
# Profiling instrumentation is always present in the binary and is selected
# when the workload starts. ENABLE_PROFILE_AICORE requires ENABLE_PROFILE=ON.
export ENABLE_PROFILE="${ENABLE_PROFILE:-OFF}"
export ENABLE_PROFILE_AICORE="${ENABLE_PROFILE_AICORE:-OFF}"
export PROFILE_FILTER_LEVEL="${PROFILE_FILTER_LEVEL:-0}"

# ── Device OS SSH password (shared by install.sh + mega_profile.sh) ──────
export MK_DEVICE_OS_PASS="${MK_DEVICE_OS_PASS:-Huawei2012#}"

# ── Library path ─────────────────────────────────────────────────────────
export LD_LIBRARY_PATH="${MEGA_KERNEL_HOME}:${MEGA_KERNEL_HOME}/lib:${LD_LIBRARY_PATH}"
echo $LD_LIBRARY_PATH
echo $MEGA_KERNEL_HOME
# ── Python path (compiled bindings) ──────────────────────────────────────
export PYTHONPATH="${MEGA_KERNEL_HOME}/../python/:${MEGA_KERNEL_HOME}/examples/models/qwen3-30B:${PYTHONPATH}"

# ── Summary ──────────────────────────────────────────────────────────────
echo "============================================"
echo " MegaKernel Environment Configuration"
echo "============================================"
echo ""
echo "  MEGA_KERNEL_HOME      = ${MEGA_KERNEL_HOME}"
echo "  MEGA_KERNEL_DIR       = ${MEGA_KERNEL_DIR}"
echo "  CANN_DIR              = ${CANN_DIR}"
echo "  ASCEND_TOOLKIT_HOME   = ${ASCEND_TOOLKIT_HOME}"
echo ""
echo "  DEVICE_ID             = ${DEVICE_ID}"
echo "  NPU_ID                = ${NPU_ID}"
echo "  DEVICE_IP             = ${DEVICE_IP}"
echo ""
echo "  MK_MOE_EXPERTS_PER_TILE = ${MK_MOE_EXPERTS_PER_TILE}"
echo ""
echo "  ENABLE_PROFILE        = ${ENABLE_PROFILE}"
echo "  ENABLE_PROFILE_AICORE = ${ENABLE_PROFILE_AICORE}"
echo "  PROFILE_FILTER_LEVEL  = ${PROFILE_FILTER_LEVEL}"
echo ""
echo "  MK_DEVICE_OS_PASS     = ${MK_DEVICE_OS_PASS}"
echo ""
echo "  LD_LIBRARY_PATH       = ${MEGA_KERNEL_HOME}:${MEGA_KERNEL_HOME}/lib:..."
echo "  PYTHONPATH            = ${PYTHONPATH}"
echo "============================================"

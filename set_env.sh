#!/bin/bash
# MegaKernel environment setup
# Usage: source set_env.sh
#
# Configures shared environment variables for building, testing, and profiling.
# Build-only vars (ENABLE_*) are in build.sh; install-only vars are in install.sh.
# All variables are set directly — modifying the script defaults takes effect on re-source.
# To override, set variables AFTER sourcing this script.

# ── Script directory ──────────────────────────────────────────────────────
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── MEGA_KERNEL_HOME (build output directory) ────────────────────────────
export MEGA_KERNEL_HOME="${_SCRIPT_DIR}/output"

# ── MEGA_KERNEL_DIR (project root) ───────────────────────────────────────
export MEGA_KERNEL_DIR="${_SCRIPT_DIR}"

# ── CANN ──────────────────────────────────────────────────────────────────
export CANN_DIR="/home/l00586294/Ascend/cann"

if [ -f "${CANN_DIR}/set_env.sh" ]; then
    source "${CANN_DIR}/set_env.sh"
fi
export ASCEND_TOOLKIT_HOME="${CANN_DIR}"

# ── Shmem ────────────────────────────────────────────────────────────────
export SHMEM_HOME_PATH="/home/l00586294/shmem/install"
if [ -f "${SHMEM_HOME_PATH}/set_env.sh" ]; then
    source "${SHMEM_HOME_PATH}/set_env.sh"
fi

# ── NPU / Device (runtime: C++ tests read DEVICE_ID, profile uses DEVICE_IP) ──
export NPU_ID="${NPU_ID:-7}"
export DEVICE_ID="${DEVICE_ID:-14}"
export DEVICE_IP=192.168.1.$(echo 199-${DEVICE_ID} | bc -q)

# ── Device OS SSH password (shared by install.sh + mega_profile.sh) ──────
export MK_DEVICE_OS_PASS="Huawei2012#"

# ── Library path ─────────────────────────────────────────────────────────
_mk_ld="${MEGA_KERNEL_HOME}:${MEGA_KERNEL_HOME}/lib"
LD_LIBRARY_PATH="${LD_LIBRARY_PATH//:${_mk_ld}/}"
LD_LIBRARY_PATH="${LD_LIBRARY_PATH//${_mk_ld}/}"
export LD_LIBRARY_PATH="${_mk_ld}:${LD_LIBRARY_PATH}"

# ── Python path (compiled bindings) ──────────────────────────────────────
_mk_pp="${MEGA_KERNEL_HOME}/examples/models/qwen3-30B"
PYTHONPATH="${PYTHONPATH//:${_mk_pp}/}"
PYTHONPATH="${PYTHONPATH//${_mk_pp}/}"
export PYTHONPATH="${_mk_pp}:${PYTHONPATH}"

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
echo "  MK_DEVICE_OS_PASS     = ${MK_DEVICE_OS_PASS}"
echo ""
echo "  LD_LIBRARY_PATH       = ${MEGA_KERNEL_HOME}:${MEGA_KERNEL_HOME}/lib:..."
echo "  PYTHONPATH            = ${MEGA_KERNEL_HOME}/examples/qwen3-30B:..."
echo "============================================"

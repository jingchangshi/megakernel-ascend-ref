#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/lib}"
BUILD_TYPE="${BUILD_TYPE:-Release}"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $*"; }

usage() {
    cat <<EOF
Usage: $0 [OPTIONS]

Build libaicpu_manager.so standalone.

Options:
  -h, --help         Show this help message

Environment variables:
  ASCEND_TOOLKIT_HOME  Path to Ascend toolkit (required)
  AICPU_MANAGER_GXX    Path to g++ 10.3.x for cross-compilation (required)
  OUTPUT_DIR           Output directory (default: ${SCRIPT_DIR}/output)

Examples:
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  AICPU_MANAGER_GXX=/path/to/g++-10.3 $0

  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  AICPU_MANAGER_GXX=/opt/gcc-10.3/bin/g++ OUTPUT_DIR=./dist $0
EOF
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage ;;
        *) log_error "Unknown option: $1"; usage ;;
    esac
done

# ── Prerequisites ──────────────────────────────────────────────────────────
# Use the aarch64 cross-compiler variant, NOT bare g++ — bare g++ may target
# a non-aarch64 architecture and pass -EL to the assembler, causing:
#   as: unrecognized option '-EL'
AICPU_MANAGER_GXX=/home/gcc-10.3.0-home/bin/aarch64-none-linux-gnu-g++
if [ ! -x "${AICPU_MANAGER_GXX}" ]; then
    # Fall back to GCC 14.3 aarch64 cross-compiler
    AICPU_MANAGER_GXX=/home/gcc-10.3.0-home/bin/g++
fi
if [ -z "${ASCEND_TOOLKIT_HOME:-}" ]; then
    log_error "ASCEND_TOOLKIT_HOME is not set."
    log_error "Please run: source /usr/local/Ascend/ascend-toolkit/set_env.sh"
    exit 1
fi

if [ -z "${AICPU_MANAGER_GXX:-}" ]; then
    log_error "AICPU_MANAGER_GXX is not set."
    log_error "Set it to the path of g++ 10.3.x (cross-compiler for ARM)."
    exit 1
fi

if [ ! -x "${AICPU_MANAGER_GXX}" ]; then
    log_error "AICPU_MANAGER_GXX does not exist or is not executable: ${AICPU_MANAGER_GXX}"
    exit 1
fi

# Compute -B flags so the cross-compiler finds its own as/ld.
# Without this, g++ may invoke a bare x86 'as' from PATH, which rejects
# the -EL flag that aarch64 GCC unconditionally passes via ASM_SPEC.
CROSS_CXX_DIR="$(dirname "${AICPU_MANAGER_GXX}")"
CROSS_TRIPLET="$(basename "${AICPU_MANAGER_GXX}" | sed 's/-g++$//')"
CROSS_TARGET_BIN="${CROSS_CXX_DIR}/../${CROSS_TRIPLET}/bin"
B_FLAGS="-B${CROSS_CXX_DIR} -B${CROSS_TARGET_BIN}"

log_info "Environment check passed"
log_info "  ASCEND_TOOLKIT_HOME  = ${ASCEND_TOOLKIT_HOME}"
log_info "  AICPU_MANAGER_GXX    = ${AICPU_MANAGER_GXX}"
log_info "  B_FLAGS              = ${B_FLAGS}"
log_info "  OUTPUT_DIR           = ${OUTPUT_DIR}"

# ── Paths ──────────────────────────────────────────────────────────────────

SRC="${SCRIPT_DIR}/system/src/core/aicpu_manager.cpp"
if [ ! -f "${SRC}" ]; then
    log_error "Source not found: ${SRC}"
    exit 1
fi

MK_INCLUDE="${SCRIPT_DIR}/system/include"
INC_FLAGS=""

add_inc() {
    INC_FLAGS="-I${1} ${INC_FLAGS}"
}

# Project headers
add_inc "${MK_INCLUDE}"
add_inc "${MK_INCLUDE}/core"
add_inc "${SCRIPT_DIR}/system/src"

# Ascend toolkit headers
add_inc "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include"
add_inc "${ASCEND_TOOLKIT_HOME}/aarch64-linux/pkg_inc"
add_inc "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/experiment/msprof"
add_inc "${ASCEND_TOOLKIT_HOME}/tools/tikicpulib/lib/include"
add_inc "${ASCEND_TOOLKIT_HOME}/include"
add_inc "${ASCEND_TOOLKIT_HOME}/include/experiment/runtime"
add_inc "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw"
add_inc "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/impl"
add_inc "${ASCEND_TOOLKIT_HOME}/compiler/tikcpp/tikcfw/interface"
add_inc "${ASCEND_TOOLKIT_HOME}/aarch64-linux/tikcpp/tikcfw"
add_inc "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn/opdev"
add_inc "${ASCEND_TOOLKIT_HOME}/aarch64-linux/include/aclnn"

# shmem 3rdparty (rte_ring)
add_inc "${SCRIPT_DIR}/3rdparty/shmem/include"
add_inc "${SCRIPT_DIR}/3rdparty/shmem/include/host_device"
add_inc "${SCRIPT_DIR}/3rdparty/shmem/src/host/utils/under_api"

# ── Compile flags ──────────────────────────────────────────────────────────

# NOTE: -march=armv8-a+nolse is required for __atomic_{load,store}_n with
# lock-free semantics on some ARM CPUs. Without it, the generated atomics
# call out to software routines that do not exist in this runtime.
# Requires g++ 10.3.x (GCC 11+ changed default to -moutline-atomics).

CXX_FLAGS="\
    -O2 \
    -fPIC \
    -shared \
    -std=c++17 \
    -march=armv8-a+nolse \
    -mno-outline-atomics \
    -static-libstdc++ -static-libgcc \
    -DASCEND_TOOLKIT_HOME=\"${ASCEND_TOOLKIT_HOME}\" \
    -DENABLE_PLATFORM_A3=${ENABLE_PLATFORM_A3:-ON} \
"

LIB_FLAGS="-L${ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64"

LIBS="\
    -lascendcl \
    -lruntime \
    -lasrtc \
    -lascendalog \
    -lacl_rtc \
    -lascend_dump \
    -lascendc_runtime \
"

# ── Build ──────────────────────────────────────────────────────────────────

mkdir -p "${OUTPUT_DIR}"

log_info "Compiling aicpu_manager..."
log_info "  ${AICPU_MANAGER_GXX} ${CXX_FLAGS}"

# First compile .o, then link — keeps the command short enough for bash logging.
OBJ="${OUTPUT_DIR}/aicpu_manager.o"
${AICPU_MANAGER_GXX} ${B_FLAGS} ${CXX_FLAGS} -c "${SRC}" \
    ${INC_FLAGS} \
    -o "${OBJ}"

LIB_OUT="${OUTPUT_DIR}/libaicpu_manager.so"
log_info "Linking ${LIB_OUT} ..."
${AICPU_MANAGER_GXX} ${B_FLAGS} \
    -shared \
    ${OBJ} \
    -o "${LIB_OUT}" \
    ${LIB_FLAGS} \
    ${LIBS} \
    -Wl,--no-undefined

rm -f "${OBJ}"

log_info "Build completed."
log_info "  ${LIB_OUT}"
log_info "  File size: $(du -h "${LIB_OUT}" | cut -f1)"

#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build"
BUILD_TYPE="${BUILD_TYPE:-Release}"
JOBS="${JOBS:-32}"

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

Build the megakernel project.

Options:
  -c, --clean        Clean build directory before building
  -j, --jobs N       Number of parallel jobs (default: ${JOBS})
  -t, --type TYPE    Build type: Release|Debug|Dump (default: ${BUILD_TYPE})
  -p, --platform P   Platform: A3 or A5 (default: A3)
  -h, --help         Show this help message

Environment variables:
  ASCEND_TOOLKIT_HOME  Path to Ascend toolkit (required)
  ENABLE_PROFILE       Set to ON to enable profiling
  ENABLE_PROFILE_AICORE  Set to ON to enable AICore profiling
  ENABLE_PLATFORM_A3   Set to ON to enable A3 platform support (AICORE_ARCH=c220)
  ENABLE_PLATFORM_A5   Set to ON to enable A5 platform support (AICORE_ARCH=c310)
  ENABLE_PRE_DISPATCH  Set to ON to enable preDispatch next depend tile to achieve aicpu's schedule and aicore's execution overlap
  BUILD_TYPE           CMake build type (default: Release)
  JOBS                 Number of parallel jobs (default: nproc)

Examples:
  # Standard build
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  $0

  # Clean build with 16 parallel jobs
  $0 -c -j 16

  # Debug build
  $0 -t Debug
EOF
    exit 0
}

CLEAN=0
PLATFORM="${PLATFORM:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        -c|--clean)  CLEAN=1; shift ;;
        -j|--jobs)   JOBS="$2"; shift 2 ;;
        -t|--type)   BUILD_TYPE="$2"; shift 2 ;;
        -p|--platform)
            case "$2" in
                A3|A5) PLATFORM="$2" ;;
                *)     log_error "Invalid platform: $2 (use A3 or A5)"; usage ;;
            esac
            shift 2 ;;
        -h|--help)   usage ;;
        *)           log_error "Unknown option: $1"; usage ;;
    esac
done

if [ -z "${PLATFORM}" ]; then
    if npu-smi info -t board -i 0 2>/dev/null | grep -q "Ascend950"; then
        PLATFORM="A5"
    else
        PLATFORM="A3"
    fi
fi

# ── Compile options (build-only) ─────────────────────────────────────────
# WARNING: ENABLE_PROFILE must stay OFF to avoid 507018 aicpu exception
export ENABLE_PROFILE="${ENABLE_PROFILE:-OFF}"
export ENABLE_PROFILE_AICORE="${ENABLE_PROFILE_AICORE:-OFF}"
if [ "${PLATFORM}" = "A3" ]; then
    export ENABLE_PLATFORM_A3=ON
    export ENABLE_PLATFORM_A5=OFF
elif [ "${PLATFORM}" = "A5" ]; then
    export ENABLE_PLATFORM_A3=OFF
    export ENABLE_PLATFORM_A5=ON
fi

# ── 互斥检查 ───────────────────────────────────────────────────────────
if [[ "${ENABLE_PLATFORM_A5}" == "ON" && "${ENABLE_PLATFORM_A3}" == "ON" ]]; then
    log_error "Cannot enable both A5 and A3 platform support simultaneously!"
    exit 1
fi

# ── 设置 AICORE_ARCH ───────────────────────────────────────────────────
AICORE_ARCH="c310"  # A5 默认值
if [[ "${ENABLE_PLATFORM_A3}" == "ON" ]]; then
    AICORE_ARCH="c220"
fi

if [ -z "${ASCEND_TOOLKIT_HOME:-}" ]; then
    log_error "ASCEND_TOOLKIT_HOME is not set."
    log_error "Please run: source set_env.sh  (which sources CANN set_env.sh)"
    exit 1
fi

# ── 设置 ENABLE_PRE_DISPATCH ───────────────────────────────────────────────────
export ENABLE_PRE_DISPATCH="${ENABLE_PRE_DISPATCH:-ON}"

log_info "Environment check passed"
log_info "  ASCEND_TOOLKIT_HOME  = ${ASCEND_TOOLKIT_HOME}"
log_info "  ENABLE_PROFILE       = ${ENABLE_PROFILE}"
log_info "  ENABLE_PROFILE_AICORE= ${ENABLE_PROFILE_AICORE}"
log_info "  ENABLE_PLATFORM_A3   = ${ENABLE_PLATFORM_A3}"
log_info "  ENABLE_PLATFORM_A5   = ${ENABLE_PLATFORM_A5}"
log_info "  ENABLE_PRE_DISPATCH  = ${ENABLE_PRE_DISPATCH}"
log_info "  AICORE_ARCH          = ${AICORE_ARCH}"
log_info "  Build type           = ${BUILD_TYPE}"
log_info "  Parallel jobs        = ${JOBS}"

cd "${SCRIPT_DIR}"

if [ "${CLEAN}" -eq 1 ]; then
    log_info "Cleaning build directory: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
    rm -rf "${SCRIPT_DIR}/output"
fi

log_info "Initializing git submodules..."
if [ -f .gitmodules ]; then
    log_info "submodule should prepared manually"
    #git submodule update --init --recursive
fi

PYTHON3_EXECUTABLE=$(which python3)

log_info "Running CMake configure..."
cmake -S . -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DPython3_EXECUTABLE="${PYTHON3_EXECUTABLE}" \
    -DAICORE_ARCH="${AICORE_ARCH}"

log_info "Building project (${JOBS} jobs)..."
cmake --build "${BUILD_DIR}" -j"${JOBS}"

log_info "Installing to output directory..."
cmake --install "${BUILD_DIR}"

log_info "Build completed successfully."
log_info "Output directory: ${SCRIPT_DIR}/output"
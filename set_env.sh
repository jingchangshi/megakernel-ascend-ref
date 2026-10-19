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
export CANN_DIR="${CANN_DIR:-/usr/local/Ascend/cann}"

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

# ── Scheduling mode ─────────────────────────────────────────────────────
# dynamic: AICPU scheduling with cross-op fusion (default).
# static: fixed CSR scheduling without cross-op fusion.
# Set before sourcing; changing the mode requires restarting Python.
export SCHEDULING_MODE="${SCHEDULING_MODE:-dynamic}"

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

# ── triton_ascend (custom-patched build required) ────────────────────────
# MegaKernel's triton operators depend on a custom-patched triton_ascend.
# The patched wheel is bundled under whl/.
# This check auto-detects the CPU architecture (aarch64 / x86_64), selects
# the matching wheel, and verifies the installed binary by comparing the
# sha256 of libtriton.so — the compiled C++ backend that contains all
# source-level patches.  Hashing ~140 MB takes < 0.1 s when page-cached.
_MK_ARCH="$(uname -m)"
case "${_MK_ARCH}" in
    aarch64) _MK_TRITON_ASCEND_WHEEL="${_SCRIPT_DIR}/whl/triton_ascend-3.2.2-cp311-cp311-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl"
             _MK_LIBTRITON_EXPECTED_HASH="aa1365ac27881664d3f6183faef718338012963d76d54c408fe888493368a2fa" ;;
    x86_64)  _MK_TRITON_ASCEND_WHEEL="${_SCRIPT_DIR}/whl/triton_ascend-3.2.2-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
             _MK_LIBTRITON_EXPECTED_HASH="00d4c73a8370a402a6e557ebea489b109128e366d8ec5d70d9400ae70c0abf53" ;;
    *)       echo "[WARNING] Unsupported architecture: ${_MK_ARCH}"
             _MK_TRITON_ASCEND_WHEEL=""
             _MK_LIBTRITON_EXPECTED_HASH="" ;;
esac

# ── Git-LFS pointer guard for the wheel ──────────────────────────────────
# `whl/*.whl` are tracked via Git LFS (see .gitattributes). On a machine
# without git-lfs, a fresh clone leaves a ~130-byte text pointer in place
# of the real ~240 MB binary; pip would then fail with a misleading error.
# Detect that situation and try to fix it transparently: when git-lfs is
# already installed, run `git lfs pull` (with prompts disabled so a
# non-interactive `source set_env.sh` fails fast instead of hanging).
# Otherwise print actionable instructions covering the common distros.
_mk_lfs_pointer_p() {
    [ -f "$1" ] || return 1
    [ "$(wc -c < "$1" 2>/dev/null)" -lt 512 ] || return 1
    head -c 50 "$1" 2>/dev/null | grep -q '^version https://git-lfs\.github\.com/spec/v1'
}

if [ -n "${_MK_TRITON_ASCEND_WHEEL}" ] && _mk_lfs_pointer_p "${_MK_TRITON_ASCEND_WHEEL}"; then
    if command -v git-lfs >/dev/null 2>&1; then
        git lfs install >/dev/null 2>&1 || true
        # Disable interactive prompts so a missing credential fails fast
        # instead of blocking a non-interactive `source set_env.sh`.
        GIT_TERMINAL_PROMPT=0 git lfs pull --include="whl/*.whl" >/dev/null 2>&1 || true
    fi
fi

if [ -n "${_MK_TRITON_ASCEND_WHEEL}" ] && _mk_lfs_pointer_p "${_MK_TRITON_ASCEND_WHEEL}"; then
    Y="\033[33m"; R="\033[0m"
    echo -e "${Y}[WARNING] triton_ascend wheel is a Git-LFS pointer, not the real binary.${R}"
    echo -e "${Y}  File: ${_MK_TRITON_ASCEND_WHEEL}${R}"
    if ! command -v git-lfs >/dev/null 2>&1; then
        echo -e "${Y}  git-lfs is not installed. Install it for your distro:${R}"
        if   command -v apt-get >/dev/null 2>&1; then echo -e "${Y}    apt-get install -y git-lfs     # Debian/Ubuntu${R}"
        elif command -v yum     >/dev/null 2>&1; then echo -e "${Y}    yum install -y git-lfs        # CentOS/openEuler/RHEL${R}"
        elif command -v dnf     >/dev/null 2>&1; then echo -e "${Y}    dnf install -y git-lfs        # Fedora${R}"
        elif command -v apk     >/dev/null 2>&1; then echo -e "${Y}    apk add --no-cache git-lfs    # Alpine${R}"
        else                                          echo -e "${Y}    (install git-lfs via your system package manager)${R}"
        fi
        echo -e "${Y}  then run:${R}"
    else
        echo -e "${Y}  git-lfs is installed but the real content could not be fetched${R}"
        echo -e "${Y}  (likely no network access to CodeHub or no cached credentials).${R}"
        echo -e "${Y}  Try manually:${R}"
    fi
    echo -e "${Y}    git lfs install${R}"
    echo -e "${Y}    git lfs pull --include=\"whl/*.whl\"${R}"
    echo -e "${Y}  then re-source this script.${R}"
fi

export MK_TRITON_ASCEND_WHEEL="${_MK_TRITON_ASCEND_WHEEL}"

python3 - "${_MK_TRITON_ASCEND_WHEEL}" "${_MK_LIBTRITON_EXPECTED_HASH}" "${_MK_ARCH}" <<'__MK_TRITON_CHECK__'
import hashlib, os, sys, importlib.metadata

WHEEL_PATH, EXPECTED_HASH, ARCH = sys.argv[1], sys.argv[2], sys.argv[3]
EXPECTED_VERSION = "3.2.2"
Y, R = "\033[33m", "\033[0m"

def warn(msg):
    print(f"{Y}[WARNING] {msg}{R}")

if not WHEEL_PATH:
    sys.exit(0)

install_cmd = f'pip install --force-reinstall --no-deps "{WHEEL_PATH}"'

# 1. Is triton_ascend installed?
try:
    version = importlib.metadata.version("triton-ascend")
except importlib.metadata.PackageNotFoundError:
    version = None

if version is None:
    warn("triton_ascend is not installed.\n"
         f"  MegaKernel requires a custom-patched build ({ARCH}).\n"
         f"  Install:  {install_cmd}")
    sys.exit(0)

# 2. Is the version correct?
if version != EXPECTED_VERSION:
    warn(f"triton_ascend {version} found, but MegaKernel needs patched "
         f"{EXPECTED_VERSION} ({ARCH}).\n"
         f"  Install:  {install_cmd}")
    sys.exit(0)

# 3. Does the compiled binary match our patched build?
try:
    import triton
    libtriton = os.path.join(os.path.dirname(triton.__file__), "_C", "libtriton.so")
    if not os.path.exists(libtriton):
        warn(f"libtriton.so not found at {libtriton}\n"
             f"  Install:  {install_cmd}")
        sys.exit(0)
    actual = hashlib.sha256(open(libtriton, "rb").read()).hexdigest()
    if actual != EXPECTED_HASH:
        warn(f"triton_ascend {EXPECTED_VERSION} ({ARCH}) is installed, but the "
             f"compiled binary does not match MegaKernel's patched build.\n"
             f"  Expected sha256: {EXPECTED_HASH}\n"
             f"  Actual   sha256: {actual}\n"
             f"  Install:  {install_cmd}")
except ImportError:
    warn("Failed to import triton. Ensure triton_ascend is properly installed.")
except Exception as e:
    warn(f"triton_ascend verification failed: {e}")
__MK_TRITON_CHECK__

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
echo "  SCHEDULING_MODE       = ${SCHEDULING_MODE}"
echo ""
echo ""
echo "  ENABLE_PROFILE        = ${ENABLE_PROFILE}"
echo "  ENABLE_PROFILE_AICORE = ${ENABLE_PROFILE_AICORE}"
echo "  PROFILE_FILTER_LEVEL  = ${PROFILE_FILTER_LEVEL}"
echo ""
echo "  MK_DEVICE_OS_PASS     = ${MK_DEVICE_OS_PASS}"
echo ""
echo "  LD_LIBRARY_PATH       = ${MEGA_KERNEL_HOME}:${MEGA_KERNEL_HOME}/lib:..."
echo "  PYTHONPATH            = ${PYTHONPATH}"
echo ""
echo "  MK_TRITON_ASCEND_WHEEL= ${MK_TRITON_ASCEND_WHEEL}"
echo "============================================"

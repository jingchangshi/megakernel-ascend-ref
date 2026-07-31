#!/bin/bash
set -euo pipefail

# MegaKernel installer
# Usage: bash install.sh
#
# Installs libaicpu_manager.so via CANN registration (default) or KO insmod.
# Prerequisites: source set_env.sh

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $*"; }

# ── Install-only defaults ────────────────────────────────────────────────
MK_INSTALL_MODE="${MK_INSTALL_MODE:-cann}"
MK_DEVICE_OS_USER="${MK_DEVICE_OS_USER:-HwHiAiUser}"
MK_DEVICE_OS_ROOT_PASS="${MK_DEVICE_OS_ROOT_PASS:-Huawei12#$}"

export DEVICE_IP=192.168.1.$((199 - DEVICE_ID))

# ── Pre-checks ───────────────────────────────────────────────────────────

check_required() {
    local missing=0

    if [ "${MK_INSTALL_MODE}" != "cann" ] && [ "${MK_INSTALL_MODE}" != "ko" ]; then
        log_error "MK_INSTALL_MODE must be 'cann' or 'ko', got: ${MK_INSTALL_MODE}"
        missing=1
    fi

    if [ "${MK_INSTALL_MODE}" = "cann" ] && [ -z "${CANN_DIR:-}" ]; then
        log_error "CANN_DIR is not set (required for cann mode)"
        missing=1
    fi

    for var in DEVICE_ID DEVICE_IP NPU_ID; do
        if [ -z "${!var:-}" ]; then
            log_error "${var} is not set"
            missing=1
        fi
    done

    if [ -z "${MK_DEVICE_OS_PASS:-}" ]; then
        log_error "MK_DEVICE_OS_PASS is not set"
        missing=1
    fi

    if [ -z "${MEGA_KERNEL_HOME:-}" ]; then
        log_error "MEGA_KERNEL_HOME is not set"
        missing=1
    elif [ ! -f "${MEGA_KERNEL_HOME}/libaicpu_manager.so" ]; then
        log_error "libaicpu_manager.so not found in MEGA_KERNEL_HOME=${MEGA_KERNEL_HOME}"
        missing=1
    fi

    if [ "${missing}" -eq 1 ]; then
        log_error "Pre-check failed. Please run: source set_env.sh"
        exit 1
    fi
}

check_required

log_info "Pre-check passed"
log_info "  MK_INSTALL_MODE    = ${MK_INSTALL_MODE}"
log_info "  CANN_DIR           = ${CANN_DIR:-N/A}"
log_info "  DEVICE_ID          = ${DEVICE_ID}"
log_info "  DEVICE_IP          = ${DEVICE_IP}"
log_info "  NPU_ID             = ${NPU_ID}"
log_info "  MEGA_KERNEL_HOME   = ${MEGA_KERNEL_HOME}"
log_info "  MK_DEVICE_OS_USER  = ${MK_DEVICE_OS_USER}"

# ── Common setup ─────────────────────────────────────────────────────────

export MEGA_KERNEL_DIR="${SCRIPT_DIR}"
export LD_LIBRARY_PATH="${MEGA_KERNEL_HOME}:${MEGA_KERNEL_HOME}/lib:${LD_LIBRARY_PATH:-}"

# Disable GSSAPIAuthentication in ssh_config
sed -i '/^[^#]/s/GSSAPIAuthentication\s*yes/GSSAPIAuthentication no/' /etc/ssh/ssh_config 2>/dev/null || true

# Locale
export LC_ALL=C.UTF-8
export LANG=C.UTF-8

# ── CANN mode ────────────────────────────────────────────────────────────

install_cann() {
    log_info "[CANN mode] Packaging libaicpu_manager.so ..."

    mkdir -p "${MEGA_KERNEL_HOME}/aicpu_kernels_device"
    cp -rf "${MEGA_KERNEL_HOME}/libaicpu_manager.so" "${MEGA_KERNEL_HOME}/aicpu_kernels_device/"

    local _orig_dir
    _orig_dir=$(pwd)
    cd "${MEGA_KERNEL_HOME}"
    tar -zcvf Ascend-aicpu_pk.tar.gz aicpu_kernels_device
    cd "${_orig_dir}"

    log_info "[CANN mode] Copying to ${CANN_DIR}/opp/built-in/op_impl/aicpu/kernel/ ${CANN_DIR}/compat/"
    cp -rf "${MEGA_KERNEL_HOME}/Ascend-aicpu_pk.tar.gz" "${CANN_DIR}/opp/built-in/op_impl/aicpu/kernel/"
    cp -rf "${MEGA_KERNEL_HOME}/Ascend-aicpu_pk.tar.gz" "${CANN_DIR}/compat/"

    # Register in ascend_package_load.ini
    local ini_file="${CANN_DIR}/conf/ascend_package_load.ini"
    if [ -f "${ini_file}" ]; then
        if grep -q "name:Ascend-aicpu_pk.tar.gz" "${ini_file}"; then
            log_info "[CANN mode] Already registered in ${ini_file}, skipping"
        else
            # Ensure file ends with newline before appending
            [ -n "$(tail -c1 "${ini_file}")" ] && echo >> "${ini_file}"
            # Confirm whether the "load_as_per_soc:false" text content is present in the "ascend_package_load.ini" file.
            if grep -q "load_as_per_soc:false" "$ini_file"; then
                cat >> "${ini_file}" << 'EOF'
name:Ascend-aicpu_pk.tar.gz
install_path:2
optional:true
package_path:compat
load_as_per_soc:false
EOF
    else
        cat >> "$ini_file" << 'EOF'
name:Ascend-aicpu_pk.tar.gz
install_path:2
optional:true
package_path:compat
EOF
            fi
            log_info "[CANN mode] Registered in ${ini_file}"
        fi
    else
        log_warn "[CANN mode] ${ini_file} not found, skipping package registration"
    fi

    log_warn "[CANN mode] Remove the security verify, following command should be excuted in Root privilege"
    log_info "[CANN mode] npu-smi info -t custom-op-secverify-enable -i $NPU_ID"
    log_info "[CANN mode] npu-smi info -t custom-op-secverify-mode -i $NPU_ID"
    log_info "[CANN mode] npu-smi set -t custom-op-secverify-enable -i $NPU_ID -d 1"
    log_info "[CANN mode] npu-smi set -t custom-op-secverify-mode -i $NPU_ID -d 0"
    secverify_enable=$(npu-smi info -t custom-op-secverify-enable -i $NPU_ID | awk '/Custom-op-secverify-enable/ {print $3}' | tr -s ' ' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
    secverify_mode=$(npu-smi info -t custom-op-secverify-mode -i $NPU_ID | awk '/Custom-op-secverify-mode/ {print $3}' | tr -s ' ' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')

    # check result
    if [ -z "$secverify_enable" ] || [ -z "$secverify_mode" ]; then
      log_info "[CANN mode] It is impossible to obtain valid values from the command. This might be due to an invalid NPU_ID or a failed command execution."
      exit 1
    fi

    if [[ "$secverify_enable" == *False* ]] || [[ "$secverify_mode" != *0* ]]; then
      # npu-smi: enable custom-op, disable secverify
      log_info "[CANN mode] Configuring npu-smi secverify ..."
      npu-smi set -t custom-op-secverify-enable -i $NPU_ID -d 1 || log_warn "[CANN mode] npu-smi failed (expected inside Docker, run on host)"
      npu-smi set -t custom-op-secverify-mode -i $NPU_ID -d 0 || true
    fi
    log_info "[CANN mode] Done"
}

# ── KO mode ──────────────────────────────────────────────────────────────

install_ko() {
    # Enable virtual NIC for device OS communication
    log_info "[KO mode] Enabling virtual NIC ..."
    ifconfig endvnic 192.168.1.100 || log_warn "[KO mode] ifconfig endvnic failed"

    local ko_src=""

    log_info "[KO mode] Detecting HDK version ..."
    if npu-smi info 2>&1 | grep -qi "26.0.rc1"; then
        log_info "[KO mode] Found HDK26.0.rc1"
        ko_src="${SCRIPT_DIR}/tools/mod/aic_pt_sig_25_6.ko"
        local ko_remote_name="aic_pt_sig_26_0.ko"
    elif npu-smi info 2>&1 | grep -qi "25.6"; then
        log_info "[KO mode] Found HDK25.6"
        ko_src="${SCRIPT_DIR}/tools/mod/aic_pt_sig_25_6.ko"
        local ko_remote_name="aic_pt_sig.ko"
    elif npu-smi info 2>&1 | grep -q "910B"; then
        log_info "[KO mode] Found Ascend 910B"
        ko_src="${SCRIPT_DIR}/tools/mod/aic_pt_sig_a2.ko"
        local ko_remote_name="aic_pt_sig.ko"
    else
        log_info "[KO mode] Found Ascend 910C (default)"
        ko_src="${SCRIPT_DIR}/tools/mod/aic_pt_sig_a3.ko"
        local ko_remote_name="aic_pt_sig.ko"
    fi

    if [ ! -f "${ko_src}" ]; then
        log_error "[KO mode] KO file not found: ${ko_src}"
        exit 1
    fi

    log_info "[KO mode] Copying ${ko_src} to device ..."
    sshpass -p "${MK_DEVICE_OS_PASS}" scp -O -o StrictHostKeyChecking=no \
        "${ko_src}" "${MK_DEVICE_OS_USER}@${DEVICE_IP}:~/${ko_remote_name}"

    log_info "[KO mode] Installing KO module on device ..."
    sshpass -p "${MK_DEVICE_OS_PASS}" ssh -o StrictHostKeyChecking=no \
        "${MK_DEVICE_OS_USER}@${DEVICE_IP}" \
        "echo ${MK_DEVICE_OS_ROOT_PASS} | su root -c 'insmod ${ko_remote_name}'"

    log_info "[KO mode] Done"
}

# ── Main ─────────────────────────────────────────────────────────────────

case "${MK_INSTALL_MODE}" in
    cann) install_cann ;;
    ko)   install_ko ;;
esac

log_info "Install completed (mode=${MK_INSTALL_MODE})"
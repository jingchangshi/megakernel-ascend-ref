#!/bin/bash
# ============================================================================
# 编译 Megakernel
# 独立使用: bash ci/build.sh
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

build_project() {
    log_step "编译 Megakernel"

    cd "${PROJECT_DIR}"

    if [[ ! -f "${PROJECT_DIR}/build.sh" ]]; then
        log_warn "build.sh 不存在，跳过编译"
        return 0
    fi

    source set_env.sh
    bash build.sh -j "$(nproc 2>/dev/null || echo 4)" 2>&1 | tee "${OUTPUT_DIR}/build.log"
    local build_ret=${PIPESTATUS[0]}

    if [[ $build_ret -ne 0 ]]; then
        log_error "编译失败 (exit code: $build_ret)"
        exit $build_ret
    fi

    log_info "编译成功"
    bash install.sh
}

# ============ 独立运行时 ============
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    mkdir -p "${OUTPUT_DIR}"
    setup_env
    build_project
fi

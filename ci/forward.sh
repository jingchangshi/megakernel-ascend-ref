#!/bin/bash
# ============================================================================
# forward 测试 — 运行 examples/models/qwen3-30B/test_forward.py
# 验证 MegaKernel 完整前向推理 pipeline
# 独立使用: bash ci/forward.sh tp=4 deviceid=12,13,14,15
# 依赖: 已执行 build.sh + install.sh
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

FORWARD_TIMEOUT=${FORWARD_TIMEOUT:-300}

run_forward_glm() {
    local tp_size=${#device_ids[@]}

    local log_file="${OUTPUT_DIR}/forward_glm_test.log"
    : > "${log_file}"

    local start_time
    start_time=$(date +%s%N)

    log_step "运行 GLM 测试 (test_forward.py) ..."
    local -a pids=()
    local rank
    for rank in $(seq 0 $((tp_size - 1))); do
        timeout "${FORWARD_TIMEOUT}" python3 "${PROJECT_DIR}/examples/models/glm_5_2/test_forward.py" \
            --tp_size "${tp_size}" --rank "${rank}" --device_id "${device_ids[$rank]}" \
            >> "${log_file}" 2>&1 &
        pids+=($!)
    done

    local rc=0
    local pid
    for pid in "${pids[@]}"; do
        wait "$pid" || rc=1
    done

    log_step "运行 MTP 测试 (run_mtp_tp2.sh) ..."
    local mtp_script="${PROJECT_DIR}/examples/models/glm_5_2/run_mtp_tp2.sh"
    export MTP_TEST_ARGS="--iterations 100"
    export MTP_TP_LOG_DIR="${OUTPUT_DIR}/mtp_logs"
    if ! timeout "${FORWARD_TIMEOUT}" \
        bash "${mtp_script}" "${device_ids[@]}" \
        >> "${log_file}" 2>&1; then
        rc=1
    fi

    local end_time
    end_time=$(date +%s%N)
    local duration=$(( (end_time - start_time) / 1000000 ))

    if [[ $rc -eq 0 ]]; then
        local status="PASS"
        log_info "GLM forward 测试通过"
    else
        local status="FAIL"
        log_error "GLM forward 测试失败"
        tail -50 "${log_file}" 2>/dev/null || true
    fi

    # 生成 JSON 结果
    jq -n \
        --arg status "$status" \
        --arg duration "$duration" \
        '{
            forward_results: [{
                status: $status,
                duration_ms: ($duration | tonumber)
            }]
        }' > "${OUTPUT_DIR}/forward_results.json"

    log_info "结果已保存到 ${OUTPUT_DIR}/forward_results.json"

    if [[ "$status" == "FAIL" ]]; then
        return 1
    fi
    return 0
}

run_forward_test() {
    log_step "forward 测试 (test_forward.py)"
    if [[ "$CI_PLATFORM" == "A5" ]]; then
        run_forward_glm
        return
    fi

    local device_id="${device_ids[0]}"
    export DEVICE_ID="${device_id}"
    # TODO:
    # export TP_SIZE="${TP}"
    export TP_SIZE=1
    export BATCH_SIZE=4

    export MODEL_PATH="${MODEL_PATH}"

    log_info "DEVICE_ID=${DEVICE_ID}  TP_SIZE=${TP_SIZE}  BATCH_SIZE=${BATCH_SIZE}  MODEL_PATH=${MODEL_PATH}"

    local test_script="${PROJECT_DIR}/examples/models/qwen3-30B/test_forward.py"
    if [[ ! -f "${test_script}" ]]; then
        log_error "未找到 test_forward.py: ${test_script}"
        return 1
    fi

    if ! (cd "${PROJECT_DIR}/ci" && bash "malloc.sh" "${DEVICE_ID}"); then
        log_warn "内存申请检测失败"
    fi

    local log_file="${OUTPUT_DIR}/forward_test.log"
    log_info "运行 test_forward.py ..."

    local start_time
    start_time=$(date +%s%N)

    timeout "${FORWARD_TIMEOUT}" python3 "${test_script}" 2>&1 | tee "${log_file}" || true

    local end_time
    end_time=$(date +%s%N)
    local duration=$(( (end_time - start_time) / 1000000 ))

    if grep -q "ALL PASSED" "${log_file}" 2>/dev/null; then
        local status="PASS"
        log_info "forward 测试通过"
    else
        local status="FAIL"
        log_error "forward 测试失败"
    fi

    # 生成 JSON 结果
    jq -n \
        --arg status "$status" \
        --arg duration "$duration" \
        '{
            forward_results: [{
                status: $status,
                duration_ms: ($duration | tonumber)
            }]
        }' > "${OUTPUT_DIR}/forward_results.json"

    log_info "结果已保存到 ${OUTPUT_DIR}/forward_results.json"

    if [[ "$status" == "FAIL" ]]; then
        return 1
    fi
    return 0
}

# ============ 独立运行时 ============
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    parse_tp_deviceid "$@"
    mkdir -p "${OUTPUT_DIR}"
    setup_env
    run_forward_test
fi

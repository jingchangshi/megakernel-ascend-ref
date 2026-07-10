#!/bin/bash
# ============================================================================
# 精度测试 — 启 server → bench_sglang.py → 停 server → JSON 结果
# 独立使用: bash ci/acc.sh tp=4 deviceid=12,13,14,15
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

run_acc_test() {
    log_step "精度测试"

    cd_to_sglang_npu

    local bench_script="${SGLANG_NPU_DIR}/benchmark/gsm8k/bench_sglang.py"
    if [[ ! -f "${bench_script}" ]]; then
        log_error "未找到 bench_sglang.py（路径: ${bench_script}）"
        jq -n '{acc_results: [{error: "bench_sglang.py not found"}]}' > "${OUTPUT_DIR}/acc_results.json"
        return 1
    fi

    local port=${PORT_ACC}
    local results=()

    # 测试组合
    local -a mrr_list=(1 4 8 16)
    for mrr in "${mrr_list[@]}"; do
        log_info "启动精度测试: max_running_requests=${mrr}"

        local ok=false
    for attempt in 1 2 3; do
        stop_server 2>/dev/null || true
        sleep 3
        launch_server "${port}" "${mrr}" "0.95" "--enable-dp-lm-head" "--max-total-tokens" "120000"
        if ! wait_for_server "${port}"; then
            log_error "服务启动失败 (mrr=${mrr})"
            continue
        fi

        log_info "开始 GSM8K 精度测试 (num_questions=${NUM_QUESTIONS}, mrr=${mrr})..."

        local log_file="${OUTPUT_DIR}/acc_mrr${mrr}.log"
        if python3 "${bench_script}" \
            --num-questions "${NUM_QUESTIONS}" \
            --host "${HOST}" \
            --port "${port}" \
            --data-path "${ACC_DATASET}" \
            --max-new-tokens 1500 \
            2>&1 | tee "${log_file}"; then
            ok=true
            break
        fi
    done

        if ! $ok; then
            log_error "精度测试失败 (mrr=${mrr})"
            continue
        fi

        # 解析结果
        local accuracy invalid latency output_throughput
        accuracy=$(grep -i "^Accuracy:" "${log_file}" 2>/dev/null | awk '{print $2}') || accuracy="-1"
        invalid=$(grep -i "^Invalid:" "${log_file}" 2>/dev/null | awk '{print $2}') || invalid="-1"
        latency=$(grep -i "^Latency:" "${log_file}" 2>/dev/null | awk '{print $2}') || latency="-1"
        output_throughput=$(grep -i "^Output throughput:" "${log_file}" 2>/dev/null | awk '{print $3}') || output_throughput="-1"

        results+=("$(jq -n \
             --arg mrr "$mrr" --arg accuracy "$accuracy"\
            --arg invalid "$invalid" --arg latency "$latency" \
            --arg output_throughput "$output_throughput" --arg num_questions "$NUM_QUESTIONS" \
            '{
                max_running_requests: ($mrr | tonumber),
                accuracy: ($accuracy | tonumber),
                invalid_ratio: ($invalid | tonumber),
                latency_sec: ($latency | tonumber),
                output_throughput_tps: ($output_throughput | tonumber),
                num_questions: ($num_questions | tonumber),
                dataset: "GSM8K"
            }')")

        log_info "mrr=${mrr} 完成: Accuracy=${accuracy}, Invalid=${invalid}"
    done

    log_info "输出 JSON"
    printf '%s\n' "${results[@]}" | jq -s '{acc_results: .}' > "${OUTPUT_DIR}/acc_results.json"
    log_info "结果已保存到 ${OUTPUT_DIR}/acc_results.json"

}

# ============ 独立运行时 ============
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    parse_tp_deviceid "$@"
    mkdir -p "${OUTPUT_DIR}"
    setup_env
    run_acc_test
    stop_server
fi

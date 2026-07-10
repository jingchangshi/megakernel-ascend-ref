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

    local port=${PORT_ACC}

    # 启动精度 server（单请求、高 mem、带 dp-lm-head）
    stop_server 2>/dev/null || true
    sleep 3
    launch_server "${port}" "1" "0.95" "--enable-dp-lm-head" "--max-total-tokens" "120000"
    wait_for_server "${port}"

    log_info "开始 GSM8K 精度测试 (num_questions=${NUM_QUESTIONS})..."

    # bench_sglang.py 在 sglang_npu 的 benchmark/gsm8k 目录下
    local bench_script="${SGLANG_NPU_DIR}/benchmark/gsm8k/bench_sglang.py"
    if [[ ! -f "${bench_script}" ]]; then
        log_error "未找到 bench_sglang.py（查找路径: ${SGLANG_NPU_DIR}/benchmark/gsm8k/bench_sglang.py）"
        echo '{"acc_result":{"error":"bench_sglang.py not found"}}' > "${OUTPUT_DIR}/acc_results.json"
        return 1
    fi

    cd "${PROJECT_DIR}"
    python3 "${bench_script}" \
        --num-questions "${NUM_QUESTIONS}" \
        --host "${HOST}" \
        --port "${port}" \
        --data-path "${DATASET_PATH}" \
        --max-new-tokens 1500 \
        2>&1 | tee "${ACC_LOG}"

    # 解析结果
    local accuracy invalid latency output_throughput
    accuracy=$(grep -i "^Accuracy:"          "${ACC_LOG}" 2>/dev/null | awk '{print $2}') || accuracy="-1"
    invalid=$(grep -i "^Invalid:"            "${ACC_LOG}" 2>/dev/null | awk '{print $2}') || invalid="-1"
    latency=$(grep -i "^Latency:"            "${ACC_LOG}" 2>/dev/null | awk '{print $3}') || latency="-1"
    output_throughput=$(grep -i "^Output throughput:" "${ACC_LOG}" 2>/dev/null | awk '{print $3}') || output_throughput="-1"

    jq -n \
        --arg accuracy "$accuracy" --arg invalid "$invalid" --arg latency "$latency" \
        --arg output_throughput "$output_throughput" --arg num_questions "$NUM_QUESTIONS" \
        '{
            acc_result: {
                accuracy: ($accuracy | tonumber),
                invalid_ratio: ($invalid | tonumber),
                latency_sec: ($latency | tonumber),
                output_throughput_tps: ($output_throughput | tonumber),
                num_questions: ($num_questions | tonumber),
                dataset: "GSM8K"
            }
        }' > "${OUTPUT_DIR}/acc_results.json"

    log_info "精度测试完成: Accuracy=${accuracy}, Invalid=${invalid}"
}

# ============ 独立运行时 ============
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    parse_tp_deviceid "$@"
    mkdir -p "${OUTPUT_DIR}"
    setup_env
    run_acc_test
    stop_server
fi

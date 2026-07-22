#!/bin/bash
# ============================================================================
# 性能测试 — 启 server → bench_serving → 停 server → JSON 结果
# 独立使用: bash ci/perf.sh tp=4 deviceid=12,13,14,15
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

run_perf_e2e_test() {
    log_step "性能测试"

    cd_to_sglang_npu

    local port=${PORT_PERF}
    local results=()

    # 测试组合
    local -a mrr_list=(1 4 8 16)
    local -a configs=("1000 300" "6000 1500")
    local mem_fraction="0.7"

    for mrr in "${mrr_list[@]}"; do
        for config in "${configs[@]}"; do
            read -r input_len output_len <<< "$config"
            local label="perf_${input_len}_${output_len}_mrr${mrr}"
            local log_file="${OUTPUT_DIR}/${label}.log"

            log_info "input=${input_len}, output=${output_len}, mrr=${mrr}"

            # 启停 server
            local ok=false
        for attempt in 1 2 3; do
            stop_server || continue
            sleep 3
            launch_server "${port}" "${mrr}" "${mem_fraction}"
            if ! wait_for_server "${port}"; then
                log_error "服务启动失败 (mrr=${mrr})"
                continue
            fi

            # num-prompts
            local num_prompts=8
            [[ "$mrr" -ge 4 ]] && num_prompts=48

            if python -m sglang.bench_serving \
                --dataset-name random \
                --backend sglang-oai-chat \
                --host "${HOST}" \
                --port "${port}" \
                --num-prompts "${num_prompts}" \
                --max-concurrency "${MAX_CONCURRENCY}" \
                --random-range-ratio 1.0 \
                --random-input-len "${input_len}" \
                --random-output-len "${output_len}" \
                --dataset-path "${PERF_DATASET}" \
                2>&1 | tee "${log_file}"; then
                ok=true
                break
            fi
        done

            if ! $ok; then
                log_error "性能测试失败 (mrr=${mrr})"
                continue
            fi

            # 解析 TPOT
            local mean_tpot median_tpot p99_tpot
            mean_tpot=$(grep -i "Mean TPOT" "${log_file}" 2>/dev/null | grep -oP '\d+\.\d+' | head -1) || mean_tpot="-1"
            median_tpot=$(grep -i "Median TPOT" "${log_file}" 2>/dev/null | grep -oP '\d+\.\d+' | head -1) || median_tpot="-1"
            p99_tpot=$(grep -i "P99 TPOT" "${log_file}" 2>/dev/null | grep -oP '\d+\.\d+' | head -1) || p99_tpot="-1"

            results+=("$(jq -n \
                --arg input_len "$input_len" --arg output_len "$output_len" --arg mrr "$mrr" \
                --arg mean "$mean_tpot" --arg median "$median_tpot" --arg p99 "$p99_tpot" \
                '{
                    input_len: ($input_len | tonumber),
                    output_len: ($output_len | tonumber),
                    max_running_requests: ($mrr | tonumber),
                    tpot_ms: {
                        mean: ($mean | tonumber),
                        median: ($median | tonumber),
                        p99: ($p99 | tonumber)
                    }
                }'
            )")

            echo "[${input_len}/${output_len} mrr=${mrr}] Mean TPOT: ${mean_tpot}ms, Median: ${median_tpot}ms, P99: ${p99_tpot}ms"
        done
    done

    log_info "输出 JSON"
    printf '%s\n' "${results[@]}" | jq -s '{perf_results: .}' > "${OUTPUT_DIR}/perf_results.json"
    log_info "结果已保存到 ${OUTPUT_DIR}/perf_results.json"
}

run_perf_case_test() {
    mkdir -p ${OUTPUT_DIR}/perf_cases
    LOCAL_TRACE="${PROJECT_DIR}/profile_trace.json" 
    for ((i = 1; i <= 6; i++)); do
        DEVICE_ID="${device_ids[0]:-14}" NPU_ID=$(( ${device_ids[0]:-14} / 2 )) INSTALL=1 bash "${SCRIPT_DIR}/run_profile.sh" bench_e2e --mode=e${i} --format json --output ${OUTPUT_DIR}/perf_e2_result.json || true
        if [ -f ${LOCAL_TRACE} ]; then
            python3 "${PROJECT_DIR}/tests/performance/perf_report.py" ${LOCAL_TRACE} --format json --output ${OUTPUT_DIR}/perf_cases/perf_e${i}_result.json || true
            rm ${LOCAL_TRACE}
        else
            echo "文件 $LOCAL_TRACE 不存在， 生成失败"
        fi
    done
}

# ============ 独立运行时 ============
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    parse_tp_deviceid "$@"
    mkdir -p "${OUTPUT_DIR}"
    setup_env
    run_perf_e2e_test
    stop_server
    run_perf_case_test
fi

#!/bin/bash
# ============================================================================
# 算子测试 – 执行所有算子单元测试，生成 JSON 汇总报告
# 用法: bash ci/ops.sh tp=4 deviceid=12,13,14,15
# 依赖: 已执行 build.sh
# 环境变量: OPS_TIMEOUT
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

OPS_TIMEOUT=${OPS_TIMEOUT:-300}

run_operator() {
    local op_name="$1"
    local type="$2"
    local exe="${BIN_DIR}/${op_name}"
    local status="PASS"
    local start_time=$(date +%s%N)

    if [[ "$type" == "multi" ]]; then
        log_info "运行 $op_name (多卡, device_ids=$device_ids)"
        local -a pids=()
        local rank_size=${#device_ids[@]}

        for rank in "${!device_ids[@]}"; do
            log_info "启动 $op_name rank=$rank, device=${device_ids[$rank]}"
            timeout "$OPS_TIMEOUT" "${exe}" "${device_ids[$rank]}" "$rank" "$rank_size" >> "$OPS_LOG_DIR/$op_name.log" 2>&1 &
            pids+=($!)
        done
        local overall_rc=0
        for idx in "${!pids[@]}"; do
            wait "${pids[$idx]}" || {
                overall_rc=$?
                log_error "$op_name rank $idx 失败 (rc=$overall_rc)"
            }
        done
        if [[ $overall_rc -ne 0 ]]; then
            status="FAIL"
            log_error "$op_name 多卡测试失败"
        else
            log_info "$op_name 多卡测试通过"
        fi
    else
        log_info "运行 $op_name (单卡, DEVICE_ID=$DEVICE_ID)"

        if ! timeout "$OPS_TIMEOUT" "${exe}" >> "$OPS_LOG_DIR/$op_name.log" 2>&1; then
            status="FAIL"
            log_error "$op_name 单卡测试失败"
        else
            log_info "$op_name 单卡测试通过"
        fi
    fi

    local end_time=$(date +%s%N)
    local duration=$(( (end_time - start_time) / 1000000 ))

    jq -n --arg name "$op_name" --arg status "$status" --arg duration "$duration" \
        '{name: $name, status: $status, duration_ms: ($duration | tonumber)}'
}


run_ops_test() {
    log_step "算子测试"

    export DEVICE_ID="${device_ids[0]}"
    log_info "DEVICE_ID=${DEVICE_ID}  device_ids=${device_ids[*]}"

    BIN_DIR="${PROJECT_DIR}/build/examples/operators"
    if [[ ! -d "$BIN_DIR" ]]; then
        log_error "算子可执行文件目录不存在: $BIN_DIR"
        log_error "请先执行编译 (build.sh)"
        exit 1
    fi

    mkdir -p "$OPS_LOG_DIR"

    # 算子列表
    local operators=(
        "add_rms_norm_exe:single"
        "all_gather_exe:multi"
        "all_reduce_exe:multi"
        "flash_attention_infer_exe:single"
        "gather_v2_exe:single"
        # "grouped_matmul_exe:single"
        "matmul_exe:single"
        "moe_compute_expert_tokens_exe:single"
        "moe_finalize_routing_v2_exe:single"
        "moe_gating_topk_softmax_exe:single"
        "moe_init_routing_exe:single"
        "rain_fusion_attention_exe:single"
        "reshape_and_cache_nd_exe:single"
        "rms_norm_exe:single"
        "rope_exe:single"
        "swiglu_forward_exe:single"
    )

    mkdir -p "$(dirname "$OPS_RESULTS_JSON")"
    local results=()
    for entry in "${operators[@]}"; do
        local op_name="${entry%:*}"
        local result
        for attempt in 1 2; do
            result=$(run_operator "$op_name" "${entry#*:}")
            if echo "$result" | jq -e '.status == "PASS"' >/dev/null 2>&1; then
                break
            fi
            [[ $attempt -eq 1 ]] && log_warn "$op_name 失败，重试中..."
        done
        results+=("$result")
    done

    # 生成 JSON
    if command -v jq &>/dev/null; then
        printf '%s\n' "${results[@]}" | jq -s '{ops_results:.}' > "$OPS_RESULTS_JSON"
        log_info "结果已保存到 $OPS_RESULTS_JSON"
    else
        log_warn "jq 未安装"
        printf '%s\n' "${results[@]}"
    fi

    if jq -e '.ops_results[] | select(.status == "FAIL")' "$OPS_RESULTS_JSON" >/dev/null 2>&1; then
        log_error "部分算子测试失败，请查看 $OPS_RESULTS_JSON"
        return 1
    else
        log_info "所有算子测试通过"
        return 0
    fi
}

# ============ 独立运行时 ============
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    parse_tp_deviceid "$@"
    mkdir -p "${OUTPUT_DIR}"
    setup_env
    run_ops_test
fi

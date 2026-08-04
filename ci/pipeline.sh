#!/bin/bash
# ============================================================================
# CI Pipeline 编排器 — 按需调用 build / perf / acc / ops，汇总报告
# 用法:
#   bash ci/pipeline.sh tp=4 deviceid=12,13,14,15            # 全开
#   bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 build      # 仅编译
#   bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 perf       # 仅性能
#   bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 acc        # 仅精度
#   bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 ops        # 仅算子测试
#   bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 forward    # 仅 forward 测试
#   bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 build perf # 组合
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

# ============ 步骤开关（默认全开） ============
RUN_BUILD=true
RUN_PERF=true
RUN_ACC=true
RUN_OPS=true
RUN_FORWARD=true
RUN_PROFILE=false

parse_steps() {
    local has_build=false
    local has_perf=false
    local has_acc=false
    local has_ops=false
    local has_forward=false
    local has_profile=false
    for arg in "$@"; do
        [[ "$arg" == "build"   ]] && has_build=true
        [[ "$arg" == "perf"    ]] && has_perf=true
        [[ "$arg" == "acc"     ]] && has_acc=true
        [[ "$arg" == "ops"     ]] && has_ops=true
        [[ "$arg" == "forward" ]] && has_forward=true
        [[ "$arg" == "profile" ]] && has_profile=true
    done
    if $has_build || $has_perf || $has_acc || $has_ops || $has_forward || $has_profile; then
        RUN_BUILD=$has_build
        RUN_PERF=$has_perf
        RUN_ACC=$has_acc
        RUN_OPS=$has_ops
        RUN_FORWARD=$has_forward
        RUN_PROFILE=$has_profile
    fi
}

# ============ 生成汇总报告 ============
generate_report() {
    log_step "生成汇总报告"

    local mega_str="disabled"
    [[ "$ENABLE_MEGA" == "true" ]] && mega_str="enabled"

    # 读取 perf / acc / ops / forward 结果
    local perf_json acc_json ops_json forward_json profile_json
    perf_json=$(cat "${OUTPUT_DIR}/perf_results.json" 2>/dev/null || echo '{}')
    acc_json=$(cat "${OUTPUT_DIR}/acc_results.json" 2>/dev/null || echo '{}')
    ops_json=$(cat "${OPS_RESULTS_JSON}" 2>/dev/null || echo '{}')
    forward_json=$(cat "${OUTPUT_DIR}/forward_results.json" 2>/dev/null || echo '{}')
    profile_json=$(cat "${OUTPUT_DIR}/profile_results.json" 2>/dev/null || echo '{}')

    echo "perf_json=$perf_json"
    echo "acc_json=$acc_json"
    echo "ops_json=$ops_json"
    echo "forward_json=$forward_json"
    echo "profile_json=$profile_json"

    # 生成最终报告
    jq -n \
        --arg pipeline "megakernel_ci" --arg timestamp "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        --arg overall_status "$PIPELINE_STATUS" --arg build_status "$BUILD_STATUS" \
        --arg model "$MODEL_PATH" --arg tp "$TP" --arg device_ids "$DEVICE_IDS_STR" \
        --arg megakernel "$mega_str" --arg host "$HOST" --arg port_perf "$PORT_PERF" \
        --arg port_acc "$PORT_ACC" --argjson perf "$perf_json" --argjson acc "$acc_json" \
        --argjson ops "$ops_json" --argjson forward "$forward_json" \
        --argjson profile "$profile_json" \
        '{
            pipeline: $pipeline,
            timestamp: $timestamp,
            status: $overall_status,
            build_status: $build_status,
            config: {
                model: $model,
                tp: ($tp | tonumber),
                device_ids: $device_ids,
                megakernel: $megakernel,
                host: $host,
                port_perf: ($port_perf | tonumber),
                port_acc: ($port_acc | tonumber)
            },
            perf: $perf,
            acc: $acc,
            ops: $ops,
            forward: $forward,
            profile: $profile
        }' > "${RESULTS_JSON}" || log_warn "生成报告失败"

    # 打印结果
    echo ""
    echo ">>> 结果: ${RESULTS_JSON}"
    cat "${RESULTS_JSON}"
    echo ""
}

# ============ 主流程 ============
main() {
    parse_tp_deviceid "$@"
    parse_steps "$@"

    mkdir -p "${OUTPUT_DIR}"

    # 定义状态变量
    BUILD_STATUS="skipped"
    PIPELINE_STATUS="completed"

    echo ""
    echo "============================================"
    echo "  Megakernel CI Pipeline"
    echo "  时间: $(date)"
    echo "  平台: ${CI_PLATFORM}"
    echo "============================================"
    echo "  模型:    ${MODEL_PATH}"
    echo "  TP:      ${TP} (device: ${DEVICE_IDS_STR})"
    echo "  Megakernel: ${ENABLE_MEGA}"
    echo "  步骤:    build=${RUN_BUILD}  perf=${RUN_PERF}  acc=${RUN_ACC}  ops=${RUN_OPS}  forward=${RUN_FORWARD}  profile=${RUN_PROFILE}"
    echo "============================================"
    echo ""

    setup_env

    export CANN_DIR="/usr/local/Ascend/cann"
    export SHMEM_HOME_PATH="/usr/local/Ascend/shmem/latest"
    source "${PROJECT_DIR}/set_env.sh"
    echo "MEGA_KERNEL_HOME=$MEGA_KERNEL_HOME"
    echo "CANN_DIR=$CANN_DIR"

    # build
    if [[ "$RUN_BUILD" == "true" ]]; then
        log_info "开始编译"
        if bash "${SCRIPT_DIR}/build.sh"; then
            BUILD_STATUS="success"
            log_info "编译成功"
        else
            BUILD_STATUS="failed"
            PIPELINE_STATUS="failed"
            log_error "编译失败，跳过后续测试"
            RUN_PERF=false
            RUN_ACC=false
            RUN_OPS=false
            RUN_FORWARD=false
        fi
    else
        log_info "跳过编译"
    fi

    local server_started=false
    # perf
    if [[ "$RUN_PERF" == "true" ]]; then
        server_started=true
        bash "${SCRIPT_DIR}/perf.sh" "$@" || { PIPELINE_STATUS="failed"; log_warn "性能测试执行失败"; }
    else
        log_info "跳过性能测试"
    fi

    # acc
    if [[ "$RUN_ACC" == "true" ]]; then
        server_started=true
        bash "${SCRIPT_DIR}/acc.sh" "$@" || { PIPELINE_STATUS="failed"; log_warn "精度测试执行失败"; }
    else
        log_info "跳过精度测试"
    fi

    stop_server
    if $server_started; then
        log_info "等待资源释放..."
        sleep 10
    fi

    # ops
    if [[ "$RUN_OPS" == "true" ]]; then
        bash "${SCRIPT_DIR}/ops.sh" "$@" || { PIPELINE_STATUS="failed"; log_warn "算子测试执行失败"; }
    else
        log_info "跳过算子测试"
    fi

    # forward
    if [[ "$RUN_FORWARD" == "true" ]]; then
        bash "${SCRIPT_DIR}/forward.sh" "$@" || { PIPELINE_STATUS="failed"; log_warn "forward 测试执行失败"; }
    else
        log_info "跳过 forward 测试"
    fi

    # profile
    if [[ "$RUN_PROFILE" == "true" ]]; then
        bash "${SCRIPT_DIR}/run_profile.sh" "$@" || { PIPELINE_STATUS="failed"; log_warn "profile 测试执行失败"; }
    else
        log_info "跳过 profile 测试"
    fi

    generate_report
    log_info "CI Pipeline 完成！"
}

# ============ 清理陷阱 ============
cleanup() { log_warn "收到退出信号，清理中..."; stop_server; exit 1; }
trap cleanup SIGINT SIGTERM

main "$@"

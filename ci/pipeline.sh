#!/bin/bash
# ============================================================================
# CI Pipeline 编排器 — 按需调用 build / perf / acc，汇总报告
# 用法:
#   bash ci/pipeline.sh tp=4 deviceid=12,13,14,15            # 全开
#   bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 build      # 仅编译
#   bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 perf       # 仅性能
#   bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 acc        # 仅精度
#   bash ci/pipeline.sh tp=4 deviceid=12,13,14,15 build perf # 组合
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

# ============ 步骤开关（默认全开） ============
RUN_BUILD=true
RUN_PERF=true
RUN_ACC=true

parse_steps() {
    local has_build=false
    local has_perf=false
    local has_acc=false
    for arg in "$@"; do
        [[ "$arg" == "build" ]] && has_build=true
        [[ "$arg" == "perf"  ]] && has_perf=true
        [[ "$arg" == "acc"   ]] && has_acc=true
    done
    if $has_build || $has_perf || $has_acc; then
        RUN_BUILD=$has_build
        RUN_PERF=$has_perf
        RUN_ACC=$has_acc
    fi
}

# ============ 生成汇总报告 ============
generate_report() {
    log_step "生成汇总报告"

    local mega_str="disabled"
    [[ "$ENABLE_MEGA" == "true" ]] && mega_str="enabled"

    # 写基础信息
    cat > "${RESULTS_JSON}" <<EOF
{
  "pipeline": "megakernel_ci",
  "timestamp": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "config": {
    "model": "${MODEL_PATH}",
    "tp": ${TP},
    "device_ids": "${DEVICE_IDS_STR}",
    "megakernel": "${mega_str}",
    "host": "${HOST}",
    "port_perf": ${PORT_PERF},
    "port_acc": ${PORT_ACC}
  },
  "status": "completed"
}
EOF

    # 合并 perf / acc 结果
    python3 -c "
import json

report = json.load(open('${RESULTS_JSON}'))

for key, fname in [('perf', 'perf_results.json'), ('acc', 'acc_results.json')]:
    path = '${OUTPUT_DIR}/' + fname
    try:
        with open(path) as f:
            report[key] = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        pass

with open('${RESULTS_JSON}', 'w') as f:
    json.dump(report, f, indent=2)
" 2>/dev/null || log_warn "JSON 合并失败"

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

    echo ""
    echo "============================================"
    echo "  Megakernel CI Pipeline"
    echo "  时间: $(date)"
    echo "============================================"
    echo "  模型:    ${MODEL_PATH}"
    echo "  TP:      ${TP} (device: ${DEVICE_IDS_STR})"
    echo "  Megakernel: ${ENABLE_MEGA}"
    echo "  步骤:    build=${RUN_BUILD}  perf=${RUN_PERF}  acc=${RUN_ACC}"
    echo "============================================"
    echo ""

    setup_env

    # build
    if [[ "$RUN_BUILD" == "true" ]]; then
        bash "${SCRIPT_DIR}/build.sh"
    else
        log_info "跳过编译"
    fi

    # perf
    if [[ "$RUN_PERF" == "true" ]]; then
        bash "${SCRIPT_DIR}/perf.sh" "$@"
    else
        log_info "跳过性能测试"
    fi

    # acc
    if [[ "$RUN_ACC" == "true" ]]; then
        bash "${SCRIPT_DIR}/acc.sh" "$@"
    else
        log_info "跳过精度测试"
    fi

    stop_server

    generate_report
    log_info "CI Pipeline 完成！"
}

# ============ 清理陷阱 ============
cleanup() { log_warn "收到退出信号，清理中..."; stop_server; exit 1; }
trap cleanup SIGINT SIGTERM

main "$@"

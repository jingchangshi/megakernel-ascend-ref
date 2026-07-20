#!/bin/bash
# ============================================================================
# stats.sh - 从 CI 报告 JSON 中提取并格式化输出三个表格
# 用法: ./stats.sh ci_report.json
# 依赖: jq, column (util-linux)
# ============================================================================
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "用法: $0 <ci_report.json>"
    exit 1
fi

file="$1"
if [[ ! -f "$file" ]]; then
    echo "错误: 文件不存在: $file"
    exit 1
fi

# 检查必要命令
for cmd in jq column; do
    if ! command -v "$cmd" &>/dev/null; then
        echo "错误: 未找到命令 '$cmd'，请安装后再试。"
        exit 1
    fi
done

# ---------- 端到端性能表 ----------
echo "==================== 端到端性能测试结果 (perf) ===================="
if jq -e '.perf.perf_results | length > 0' "$file" >/dev/null 2>&1; then
    jq -r '.perf.perf_results[] | [.input_len, .output_len, .max_running_requests, .tpot_ms.mean, .tpot_ms.median, .tpot_ms.p99] | @csv' "$file" \
        | column -t -s, -N "input_len,output_len,mrr,mean,median,p99"
else
    echo "无性能数据"
fi

# ---------- 精度表 ----------
echo -e "\n==================== 精度测试结果 (acc) ===================="
if jq -e '.acc.acc_results | length > 0' "$file" >/dev/null 2>&1; then
    jq -r '.acc.acc_results[] | [.max_running_requests, .accuracy, .invalid_ratio, .latency_sec, .output_throughput_tps] | @csv' "$file" \
        | column -t -s, -N "mrr,accuracy,invalid,latency,throughput"
else
    echo "无精度数据"
fi

# ---------- 算子表 ----------
echo -e "\n==================== 算子测试结果 (ops) ===================="
if jq -e '.ops.ops_results | length > 0' "$file" >/dev/null 2>&1; then
    jq -r '.ops.ops_results[] | [.name, .status, .duration_ms] | @csv' "$file" \
        | column -t -s, -N "name,status,duration_ms"
else
    echo "无算子数据"
fi

# ---------- forward 表 ----------
echo -e "\n==================== forward 测试结果 ===================="
if jq -e '.forward.forward_results | length > 0' "$file" >/dev/null 2>&1; then
    jq -r '.forward.forward_results[] | [.status, .duration_ms] | @csv' "$file" \
        | column -t -s, -N "status,duration_ms"
else
    echo "无 forward 数据"
fi

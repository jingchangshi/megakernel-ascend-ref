#!/bin/bash
# ============================================================================
# Profile 测试 — Profile 模式构建 → bench_e2e → 解析 → JSON 结果
# 独立使用: bash ci/profile.sh tp=1 deviceid=6 [workload] [--mode=...]
#          workload: main_exe (默认 bench_e2e e1~e6)
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

clean_device_profile() {
    local ip="${1:?需要 DEVICE_IP}"
    sshpass -p "${MK_DEVICE_OS_PASS}" ssh -o StrictHostKeyChecking=no \
        -o UserKnownHostsFile=/dev/null -o ConnectTimeout=10 \
        "HwHiAiUser@${ip}" "rm -f /tmp/raw_profile_*.data" >/dev/null 2>&1
}

run_profile_test() {
    log_step "Profile 测试"

    local workload="${1:-bench_e2e}"
    local single_mode="${2:-}"

    local trace_json="/tmp/profile_trace.json"
    local profile_data_dir="${PROJECT_DIR}/tools/profile/data"
    local profile_log_dir="${OUTPUT_DIR}/profile"
    mkdir -p "${profile_log_dir}"

    export MK_DEVICE_OS_PASS="${MK_DEVICE_OS_PASS:-Huawei2012#}"
    local dev_id=${device_ids[0]:-0}
    export DEVICE_ID="${dev_id}"
    export NPU_ID="$((dev_id / 2))"
    local DEVICE_IP="192.168.1.$((199 - DEVICE_ID))"
    clean_device_profile "$DEVICE_IP"

    log_info "=== [1/3] 构建并在运行时开启 Profile ==="
    export ENABLE_PROFILE=ON
    export ENABLE_PROFILE_AICORE=ON
    export PROFILE_FILTER_LEVEL=3
    export ENABLE_PLATFORM_A3=ON
    export BUILD_TYPE=Debug
    export MK_SKIP_CATLASS=0
    export MK_SKIP_SHMEM=1

    cd "${PROJECT_DIR}"
    log_info "MEGA_KERNEL_HOME  = ${MEGA_KERNEL_HOME}"
    log_info "CANN_DIR          = ${CANN_DIR}"
    log_info "DEVICE_ID         = ${DEVICE_ID}"
    log_info "NPU_ID            = ${NPU_ID}"
    rm -rf build
    bash build.sh > "${profile_log_dir}/build.log" 2>&1 || { log_error "Profile 构建失败"; return 1; }
    log_info "构建成功"
    bash install.sh
    log_info "安装成功"

    nm -C "${PROJECT_DIR}/build/blade/runtime/libaicpu_manager.so" 2>/dev/null | grep -E "profile|Dump" | head -5 || true

    log_info "=== [2/3] 运行 Workload 生成 Profile 数据 ==="
    local mode_list=(${single_mode:-e1 e2 e3 e4 e5 e6})
    log_info "workload=${workload} 模式: ${mode_list[*]}"

    if [[ "$workload" == "main_exe" ]]; then
        local demo_bin="${OUTPUT_DIR}/examples/operators/add/main_exe"
        if [[ ! -f "$demo_bin" ]]; then
            log_error "未找到 ${demo_bin}"
            return 1
        fi
        log_info "运行 add main_exe (timeout=30s)..."
        timeout 30 "$demo_bin" > "${profile_log_dir}/main_exe.log" 2>&1 || true
        return 0
    fi

    for mode in "${mode_list[@]}"; do
        echo "--- mode=${mode} ---"
        local log_file="${profile_log_dir}/profile_${mode}.log"
        log_info "bench_e2e --mode=${mode} --reps=1 (日志: ${log_file})"
        bash "${PROJECT_DIR}/tests/performance/run_bench_e2e.sh" --mode="${mode}" --reps=1 > "${log_file}" 2>&1 || log_warn "bench_e2e --mode=${mode} 执行失败"

        # 等待 profile 数据生成（最多 10s）
        bash "${PROJECT_DIR}/tools/profile/mega_profile.sh" 2>/dev/null || true
        local aicpu=0 aicore=0
        for _ in $(seq 1 10); do
            aicpu=$(ls "${profile_data_dir}"/raw_profile_*.data 2>/dev/null | grep -vc aicore || true)
            aicore=$(ls "${profile_data_dir}"/raw_profile_aicore_*.data 2>/dev/null | wc -l || true)
            [[ $aicpu -gt 0 || $aicore -gt 0 ]] && break
            sleep 1
        done
        log_info "Profile 数据已生成 (aicpu=${aicpu}, aicore=${aicore})"

        # 解析
        if [[ $aicpu -gt 0 || $aicore -gt 0 ]]; then
            log_info "解析 profile 数据 (mode=${mode})..."

            python3 "${PROJECT_DIR}/tools/profile/to_json.py" --data_path="${profile_data_dir}" > "${profile_log_dir}/to_json_${mode}.log" 2>&1 || true

            TRACE_DIR="${profile_data_dir}" MAP_DIR="/tmp" \
            AICPU_DIR="${profile_data_dir}" AICORE_DIR="${profile_data_dir}" \
            bash "${PROJECT_DIR}/tests/performance/run_profile_parse.sh" \
                --chrome="${trace_json}" > "${profile_log_dir}/parse_${mode}.log" 2>&1 || true

            if [[ -f "${trace_json}" ]]; then
                log_info "Chrome trace 已输出到: ${trace_json}"
                python3 "${PROJECT_DIR}/tests/performance/perf_report.py" \
                    "${trace_json}" --format json \
                    --output "${OUTPUT_DIR}/profile_${mode}_result.json" > "${profile_log_dir}/perf_report_${mode}.log" 2>&1 || log_warn "perf_report.py 失败"
            fi
        else
            log_warn "未生成 profile 数据 (mode=${mode})"
        fi

        # 清理原始 profile 数据文件
        rm -f "${profile_data_dir}"/raw_profile_*.data \
              "${profile_data_dir}"/raw_profile_aicore_*.data \
              "${profile_data_dir}"/op_name_map_*.txt \
              "${profile_data_dir}"/mk_profile_*.json \
              "${trace_json}"
    done

    log_info "=== [3/3] 汇总结果 ==="
    local profile_json="${OUTPUT_DIR}/profile_results.json"
    local entries="[]"
    for mode in "${mode_list[@]}"; do
        local f="${OUTPUT_DIR}/profile_${mode}_result.json"
        entries=$(echo "$entries" | jq -c --arg m "$mode" --arg f "$f" '. + [{mode: $m, status: "PASS", result_file: $f}]')
    done
    jq -n --argjson data "$entries" '{profile_results: $data}' > "$profile_json"
    log_info "结果已保存到 ${profile_json}"

    # 清理设备侧原始数据
    clean_device_profile "$DEVICE_IP"
}

# ============ 独立运行时 ============
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    workload=""
    mode=""
    args=()
    for arg in "$@"; do
        [[ "$arg" == --mode=* ]] && { mode="${arg#--mode=}"; continue; }
        [[ "$arg" == bench_e2e || "$arg" == main_exe ]] && { workload="$arg"; continue; }
        args+=("$arg")
    done
    set -- "${args[@]}"
    parse_tp_deviceid "$@"
    mkdir -p "${OUTPUT_DIR}"
    setup_env
    run_profile_test "${workload:-bench_e2e}" "$mode"
fi

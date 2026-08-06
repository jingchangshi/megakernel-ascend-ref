#!/bin/bash
# ============================================================================
# CI 公共模块 — 颜色、日志、默认参数、环境准备、Server 启停
# ============================================================================

# 防止重复 source
[[ -n "${_CI_COMMON_LOADED:-}" ]] && return
_CI_COMMON_LOADED=true

# ============ 颜色 ============
RED='\033[0;31m';    GREEN='\033[0;32m'
YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

log_info()  { echo -e "${GREEN}[INFO]${NC} $*" >&2; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC} $*" >&2; }
log_error() { echo -e "${RED}[ERROR]${NC} $*" >&2; }
log_step()  { echo -e "${CYAN}[STEP]${NC} $*" >&2; }

# ============ CI 根目录 ============
CI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${CI_DIR}/.." && pwd)"

# ============ 默认参数 ============
CI_PLATFORM="${CI_PLATFORM:-}"
MODEL_PATH="${MODEL_PATH:-/mnt/nfs_share/weights/Qwen3-30B-A3B}"
HOST="${HOST:-0.0.0.0}"
PORT_PERF="${PORT_PERF:-30001}"
PORT_ACC="${PORT_ACC:-30000}"
PERF_DATASET="${PERF_DATASET:-/home/l30075062/data/GSM8K-in1000-bs48_qwen3-30b.jsonl}"
ACC_DATASET="${ACC_DATASET:-/home/l00586294/dataset/process_gsm8k/GSM8K.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/../results}"

# sglang_npu 目录（测试需在此目录下运行）
SGLANG_NPU_DIR="${SGLANG_NPU_DIR:-}"
# 如果未指定，尝试从上游查找
if [[ -z "$SGLANG_NPU_DIR" ]]; then
    for candidate in "${PROJECT_DIR}/../sglang_npu" "${PROJECT_DIR}/../../sglang_npu"; do
        if [[ -d "$candidate" ]]; then
            SGLANG_NPU_DIR="$candidate"
            break
        fi
    done
fi

NUM_QUESTIONS="${NUM_QUESTIONS:-200}"
LAYERS="${LAYERS:-48}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-16}"
CI_MODE="${CI_MODE:-false}"

# Megakernel 开关（默认启用）
ENABLE_MEGA="${ENABLE_MEGA:-true}"

# 结果文件
RESULTS_JSON="${OUTPUT_DIR}/ci_report.json"
PERF_LOG="${OUTPUT_DIR}/perf_results.log"
ACC_LOG="${OUTPUT_DIR}/acc_results.log"
SERVER_LOG="${OUTPUT_DIR}/server.log"
SERVER_PID_FILE="${OUTPUT_DIR}/server_pid.txt"
OPS_RESULTS_JSON="${OUTPUT_DIR}/ops_results.json"
OPS_LOG_DIR="${OUTPUT_DIR}/ops"

# ============ 环境准备 ============
setup_env() {
    # 系统调优
    echo performance 2>/dev/null | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null || true
    sysctl -w vm.swappiness=0 2>/dev/null || true
    sysctl -w kernel.numa_balancing=0 2>/dev/null || true

    # SGLang / Ascend 环境变量
    export SGLANG_SET_CPU_AFFINITY=1
    export ASCEND_LAUNCH_BLOCKING=0
    export CPU_AFFINITY_CONF=1
    export HCCL_BUFFSIZE=400
    export HCCL_SOCKET_IFNAME=lo
    export GLOO_SOCKET_IFNAME=lo
    export HCCL_OP_EXPANSION_MODE="AIV"
    export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
    export SGLANG_ENABLE_SPEC_V2=1
    export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600

    # 代理清理
    unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY

    # Megakernel 开关
    if [[ "$ENABLE_MEGA" == "true" ]]; then
        export ENABLE_MEGAKERNEL=true
        log_info "Megakernel: 启用"
    else
        unset ENABLE_MEGAKERNEL
        log_info "Megakernel: 禁用"
    fi

    export CANN_DIR="/usr/local/Ascend/cann"
    export SHMEM_HOME_PATH="/usr/local/Ascend/shmem/latest"
    if [[ -z "${CI_PLATFORM:-}" ]]; then
        local detected="A3"
        if npu-smi info -t board -i 0 2>/dev/null | grep -q "Ascend950"; then
            detected="A5"
        fi
        CI_PLATFORM="${detected}"
        log_info "自动检测平台: ${CI_PLATFORM}"
    fi

    cd "${PROJECT_DIR}"
    sed -i 's#export CANN_DIR="[^"]*"#export CANN_DIR="/usr/local/Ascend/cann"#g' set_env.sh
    sed -i 's#export SHMEM_HOME_PATH="[^"]*"#export SHMEM_HOME_PATH="/usr/local/Ascend/shmem/latest"#g' set_env.sh
    source set_env.sh > /dev/null
    echo "MEGA_KERNEL_HOME=$MEGA_KERNEL_HOME"
    echo "CANN_DIR=$CANN_DIR"

    # git submodule update --init
}

# ============ Server 命令构建 ============
build_server_cmd() {
    local port=$1
    local max_running=$2
    local mem_fraction=$3
    shift 3

    cmd=(
        python3 -m sglang.launch_server
        --weight-loader-disable-mmap
        --device npu
        --trust-remote-code
        --attention-backend ascend
        --tp-size "${TP}"
        --base-gpu-id "${BASE_GPU_ID}"
        --model-path "${MODEL_PATH}"
        --host "${HOST}"
        --port "${port}"
        --nnodes 1
        --node-rank 0
        --mem-fraction-static "${mem_fraction}"
        --max-running-requests "${max_running}"
        --disable-radix-cache
        --chunked-prefill-size -1
        --max-prefill-tokens 35000
        --dtype bfloat16
        "$@"   # 额外参数（如 --enable-dp-lm-head）
    )

    echo "${cmd[@]}"
}

launch_server() {
    local port=$1
    local max_running=${2:-1}
    local mem_fraction=${3:-0.7}
    shift 3
    local extra_args=("$@")

    log_info "启动服务 (port=${port}, max-running=${max_running}, megakernel=${ENABLE_MEGA})"

    local cmd_str
    cmd_str=$(build_server_cmd "${port}" "${max_running}" "${mem_fraction}" "${extra_args[@]}")
    eval "nohup ${cmd_str} > '${SERVER_LOG}' 2>&1 &"
    echo $! > "${SERVER_PID_FILE}"
    log_info "服务 PID: $!"
}

wait_for_server() {
    local port=$1
    local host=${HOST:-0.0.0.0}
    local max_wait=600
    local waited=0

    log_info "等待服务就绪 (port=${port}, 超时 ${max_wait}s)..."
    sleep 5

    while ! (echo > "/dev/tcp/${host}/${port}") 2>/dev/null; do
        sleep 2
        waited=$((waited + 2))
        if [[ -f "${SERVER_PID_FILE}" ]]; then
            local pid=$(cat "${SERVER_PID_FILE}" 2>/dev/null)
            if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
                log_error "服务进程 (PID $pid) 已退出"
                echo "=== 最后 50 行日志 ==="
                tail -50 "${SERVER_LOG}" 2>/dev/null || true
                stop_server
                return 1
            fi
        fi
        if [[ $waited -ge $max_wait ]]; then
            log_error "服务启动超时 (${max_wait}s)"
            echo "=== 最后 50 行日志 ==="
            tail -50 "${SERVER_LOG}" 2>/dev/null || true
            stop_server
            return 1
        fi
        if [[ $((waited % 10)) -eq 0 ]]; then
            echo "  等待中... (${waited}s)"
        fi
    done
    log_info "服务已就绪 (耗时 ${waited}s)"
    return 0
}

_kill_pg() {
    local pid=$1
    [[ -z "$pid" ]] && return 0
    kill -0 "$pid" 2>/dev/null || return 0
    kill -TERM -"$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
    local i
    for i in {1..5}; do
        kill -0 "$pid" 2>/dev/null || return 0
        sleep 2
    done
    kill -KILL -"$pid" 2>/dev/null || true
    kill -KILL "$pid" 2>/dev/null || true
}

stop_server() {
    log_info "停止服务..."

    if [[ -f "${SERVER_PID_FILE}" ]]; then
        local pid
        pid=$(cat "${SERVER_PID_FILE}" 2>/dev/null)
        _kill_pg "$pid"
        rm -f "${SERVER_PID_FILE}"
    fi

    local pids
    pids=$(lsof -ti:"${PORT_PERF}" 2>/dev/null) || true
    for pid in $pids; do _kill_pg "$pid"; done
    pids=$(lsof -ti:"${PORT_ACC}" 2>/dev/null) || true
    for pid in $pids; do _kill_pg "$pid"; done
    pids=$(pgrep -f 'sglang\.launch_server|sglang\.bench' 2>/dev/null) || true
    for pid in $pids; do _kill_pg "$pid"; done

    if pgrep -f 'sglang\.launch_server|sglang\.bench' 2>/dev/null | grep -q . \
        || lsof -ti:"${PORT_PERF}" 2>/dev/null | grep -q . \
        || lsof -ti:"${PORT_ACC}" 2>/dev/null | grep -q .; then
        log_error "停止服务失败"
        return 1
    fi

    log_info "服务已停止"
    return 0
}

# ============ 切换到 sglang 目录 ============
cd_to_sglang_npu() {
    if [[ -z "$SGLANG_NPU_DIR" ]]; then
        log_error "SGLANG_NPU_DIR 未设置，且未自动找到 sglang_npu 目录"
        log_error "请设置环境变量: export SGLANG_NPU_DIR=/path/to/sglang_npu"
        exit 1
    fi
    if [[ ! -d "$SGLANG_NPU_DIR" ]]; then
        log_error "SGLANG_NPU_DIR 不存在: $SGLANG_NPU_DIR"
        exit 1
    fi
    export PYTHONPATH="${SGLANG_NPU_DIR}/python:${PYTHONPATH:-}"
    cd "$SGLANG_NPU_DIR"
    log_info "切换到 sglang_npu 目录: $SGLANG_NPU_DIR"
}

# ============ 参数解析（公共部分） ============
parse_tp_deviceid() {
    for arg in "$@"; do
        if [[ "$arg" =~ ^tp=([0-9]+)$ ]]; then
            TP="${BASH_REMATCH[1]}"
        elif [[ "$arg" =~ ^deviceid=([0-9,]+)$ ]]; then
            DEVICE_IDS_STR="${BASH_REMATCH[1]}"
            IFS=',' read -ra device_ids <<< "${BASH_REMATCH[1]}"
        fi
    done

    TP="${TP:-}"
    DEVICE_IDS_STR="${DEVICE_IDS_STR:-}"
    BASE_GPU_ID="${device_ids[0]:-}"

    if [[ -z "${TP}" ]]; then
        log_error "缺少必需参数: tp=N"
        exit 1
    fi
    if [[ -z "${DEVICE_IDS_STR}" ]]; then
        log_error "缺少必需参数: deviceid=x,y,z"
        exit 1
    fi
    if [[ ${#device_ids[@]} -ne ${TP} ]]; then
        log_error "deviceid 数量 (${#device_ids[@]}) 与 tp 值 (${TP}) 不匹配"
        exit 1
    fi
}

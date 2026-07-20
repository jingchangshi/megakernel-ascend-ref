#!/usr/bin/env bash
#
# run_profile.sh — 一键式 Profile 测试脚本
# 由 run_ssh.sh 在远程容器内调用，负责:
#   1. 以 ENABLE_PROFILE=ON 模式构建
#   2. 运行 workload 生成 profile 数据
#   3. 解析 profile 数据 (TC-S1/S2/S3/A3)
#   4. 输出 Chrome trace JSON 并拷贝回本地
#
# 用法 (本地执行):
#   bash run_profile.sh [workload=main_exe|bench_e2e] [--mode=e1|e2|e3|e4|e5]
#
# 环境变量:
#   DEVICE_ID  — NPU 设备号 (默认: 0)
#   NPU_ID     — NPU 物理 ID，用于 npu-smi 命令 (默认: 0)
#
# 示例:
#   DEVICE_ID=2 NPU_ID=2 bash run_profile.sh                # 指定设备，默认 workload
#   DEVICE_ID=2 NPU_ID=2 bash run_profile.sh bench_e2e      # bench_e2e，默认 mode=e1
#   DEVICE_ID=2 NPU_ID=2 bash run_profile.sh bench_e2e --mode=e4  # bench_e2e + TC-E4
#   bash run_ssh.sh bash run_profile.sh                     # 使用默认设备 (0)
#
set -eo pipefail 2>/dev/null || set -eo

PROJECT_DIR="$(pwd)"
cd "${PROJECT_DIR}"
OUTPUT_DIR="${PROJECT_DIR}/output"
BUILD_DIR="${PROJECT_DIR}/build"

MEGA_KERNEL_HOME="${OUTPUT_DIR}"
export MEGA_KERNEL_HOME

# 解析参数
FAKE_DATA=false
WORKLOAD=""
BENCH_BIN=""
BENCH_MODE=""
for arg in "$@"; do
    case "${arg}" in
        --fake) FAKE_DATA=true ;;
        --fake=*) FAKE_DATA=true ;;
        --mode=*) BENCH_MODE="${arg#--mode=}" ;;
        *)
            if [ -z "${WORKLOAD}" ]; then
                WORKLOAD="${arg}"
            elif [ -z "${BENCH_BIN}" ]; then
                BENCH_BIN="${arg}"
            fi
            ;;
    esac
done
WORKLOAD="${WORKLOAD:-main_exe}"

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; NC='\033[0m'; BOLD='\033[1m'
info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; }
step()  { echo; echo -e "${BOLD}=== [$1/$2] $3 ===${NC}"; }

clean_device_profile() {
    info "清理设备侧 profile 原始数据 (${DEVICE_IP})..."
    sshpass -p "${MK_DEVICE_OS_PASS}" ssh -o StrictHostKeyChecking=no HwHiAiUser@${DEVICE_IP} \
        "rm -f /tmp/raw_profile_*.data" 2>/dev/null || \
        warn "设备侧清理失败 (可能 ${DEVICE_IP} 不可达)"
}

# 输出文件
TRACE_JSON="/tmp/profile_trace.json"

# ── Step 1: 以 Profile 模式构建 ──────────────────────────────────────
step 1 5 "Profile 模式构建 (ENABLE_PROFILE=ON)"

source set_env.sh

export ENABLE_PROFILE=ON
export ENABLE_PROFILE_AICORE=ON
export ENABLE_PLATFORM_A3=ON
export MK_SKIP_CATLASS=0
export MK_SKIP_SHMEM=1
export BUILD_TYPE=Debug

export ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
export CANN_DIR="${ASCEND_HOME_PATH}"
export ASCEND_TOOLKIT_HOME="${ASCEND_HOME_PATH}"
export MEGA_KERNEL_DIR="${PROJECT_DIR}"
export DEVICE_ID="${DEVICE_ID:-0}"
export NPU_ID="${NPU_ID:-0}"
export SHMEM_HOME_PATH="/usr/local/Ascend/shmem/latest"

CANN_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
export LD_LIBRARY_PATH="${MEGA_KERNEL_HOME}/lib:${MEGA_KERNEL_HOME}:${BUILD_DIR}/blade/runtime:${CANN_PATH}/aarch64-linux/lib64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"


info "MEGA_KERNEL_HOME  = ${MEGA_KERNEL_HOME}"
info "CANN_DIR          = ${CANN_DIR}"
info "DEVICE_ID         = ${DEVICE_ID}"
info "NPU_ID            = ${NPU_ID}"
info "CANN_PATH        = ${CANN_PATH}"

#export SHMEM_HOME_PATH="/home/l00586294/shmem"
#source /home/l00586294/shmem/install/set_env.sh 

rm -rf build
bash build.sh
info "构建完成"

# 验证 .so 是否确实被重新编译 (比源文件新)
LIBMEGA_SO="${BUILD_DIR}/blade/runtime/libmega.so"
if [ -f "${LIBMEGA_SO}" ]; then
    SOURCE_NEWER=$(find "${PROJECT_DIR}/blade/runtime/core" -name '*.cpp' -newer "${LIBMEGA_SO}" 2>/dev/null | head -1)
    if [ -n "${SOURCE_NEWER}" ]; then
        warn "源文件 ${SOURCE_NEWER##*/} 比 libmega.so 新 — 构建可能未生效，建议 build.sh -c 清理重建"
    fi
fi

nm -C build/blade/runtime/libaicpu_manager.so | grep -E "profile|Dump"

# ── Step 2: 设置设备 ──────────────────────────────────────────────
step 2 5 "设置设备"

# Only source set_env.sh for MK_DEVICE_OS_PASS if not already set
# (set_env.sh contains LOCAL paths that DON'T exist inside the container)
if [ -z "${MK_DEVICE_OS_PASS:-}" ]; then
    export MK_DEVICE_OS_PASS="Huawei2012#"
fi

# 清理旧的 profile 数据和 op name 映射文件
rm -f /tmp/raw_profile_*.data /tmp/raw_profile_aicore_*.data /tmp/op_name_map_*.txt
clean_device_profile

info "custom-op-secverify-enable -i ${NPU_ID}:"
npu-smi info -t custom-op-secverify-enable -i ${NPU_ID}
info "custom-op-secverify-mode -i ${NPU_ID}:"
npu-smi info -t custom-op-secverify-mode -i ${NPU_ID}

secverify_modes=$(npu-smi info -t custom-op-secverify-mode -i ${NPU_ID} | grep "Custom-op-secverify-mode" | awk -F: '{print $2}' | tr -d '[:space:]')

if [[ "$secverify_modes" == "1" || "${INSTALL}" == "1" ]]; then
    echo "WARN: 需要在远程服务器手工运行 DEVICE=${NPU_ID} bash run_profile.sh"
    bash install.sh
else
    echo "INFO: custom-op-secverify-mode 已设置为 0，继续运行 workload"
fi

# ── Step 3: 运行 Workload 生成 Profile 数据 ─────────────────────────
step 3 5 "运行 Workload 生成 Profile 数据"

case "${WORKLOAD}" in
    main_exe)
        DEMO_BIN="${OUTPUT_DIR}/examples/operators/add/main_exe"
        if [ ! -f "${DEMO_BIN}" ]; then
            error "未找到 ${DEMO_BIN}"
            exit 1
        fi
        info "运行 add main_exe (timeout=30s)..."
        timeout 30 "${DEMO_BIN}" 2>&1 || echo "[main_exe exit=$?]"
        ;;
    bench_e2e)
        BENCH_MODE="${BENCH_MODE:-e1}"
        if [ ! -f "${BENCH_BIN}" ]; then
            info "编译 bench_e2e ... run_bench_e2e.sh --mode=${BENCH_MODE}"
            bash "${PROJECT_DIR}/tests/performance/run_bench_e2e.sh" --mode="${BENCH_MODE}" --reps=1 2>&1 || true
        else
            info "运行 bench_e2e --mode=${BENCH_MODE} --reps=1 ..."
            "${BENCH_BIN}" --mode="${BENCH_MODE}" --reps=1 2>&1 || true
        fi
        ;;
    *)
        error "未知 workload: ${WORKLOAD}，支持: main_exe, bench_e2e"
        exit 1
        ;;
esac

# ── Step 4: Dump Device Profile 数据 ──────────────────────────────────────────
step 4 5 "Dump Device Profile 数据"
# 等待 AICPU 线程完成 profile dump (retry up to 10s)
PROFILE_DATA_DIR="${PROJECT_DIR}/tools/profile/data"
bash ${PROJECT_DIR}/tools/profile/mega_profile.sh

for _ in $(seq 1 10); do
    AICPU_FILES=$(ls ${PROFILE_DATA_DIR}/raw_profile_*.data 2>/dev/null | grep -v aicore | wc -l || true)
    AICORE_FILES=$(ls ${PROFILE_DATA_DIR}/raw_profile_aicore_*.data 2>/dev/null | wc -l || true)
    if [ "${AICPU_FILES}" -gt 0 ] || [ "${AICORE_FILES}" -gt 0 ]; then
        info "Profile 数据已生成 (aicpu=${AICPU_FILES}, aicore=${AICORE_FILES})"
        break
    fi
    sleep 1
done

info "AICPU profile 文件: ${AICPU_FILES}"
info "AICore profile 文件: ${AICORE_FILES}"

# 获取设备侧日志
LOG_DIR="logs"
mkdir ${LOG_DIR} 2>/dev/null || true
LATEST_LOG=$(sshpass -p "${MK_DEVICE_OS_PASS}" ssh "HwHiAiUser@${DEVICE_IP}" "ls -t /var/log/npu/hisi_logs/mega_pk_*log.log 2>/dev/null | head -n 1")
if [ -n "$LATEST_LOG" ]; then
    echo "找到最新的日志文件: $LATEST_LOG，正在下载..."
    sshpass -p "${MK_DEVICE_OS_PASS}" scp -O -o StrictHostKeyChecking=no HwHiAiUser@${DEVICE_IP}:${LATEST_LOG} ${LOG_DIR}
    ls $LOG_DIR
else
    echo "未在远程服务器${DEVICE_IP}的 /var/log/npu/hisi_logs/ 目录下找到符合 'mega_pk_*log.log' 的文件。"
fi


# ── Step 5: 解析 Profile 并输出 Chrome Trace ─────────────────────────
step 5 5 "解析 Profile 数据并输出 Chrome Trace"

# 先用 to_json.py 生成基础 trace JSON (含正确时间转换和 metadata 事件)
info "生成基础 trace JSON (to_json.py)..."
python3 "${PROJECT_DIR}/tools/profile/to_json.py" --data_path="${PROFILE_DATA_DIR}" || warn "to_json.py 执行失败"

TRACE_DIR=${PROFILE_DATA_DIR} MAP_DIR="/tmp" AICPU_DIR=${PROFILE_DATA_DIR} AICORE_DIR=${PROFILE_DATA_DIR} \
bash "${PROJECT_DIR}/tests/performance/run_profile_parse.sh" \
    --chrome="${TRACE_JSON}" 2>&1 || true

if [ -f "${TRACE_JSON}" ]; then
    info "Chrome trace 已输出到: ${TRACE_JSON}"
    info "在 Chrome 浏览器中打开 chrome://tracing 加载此文件即可可视化"

    LOCAL_TRACE="${PROJECT_DIR}/profile_trace.json"
    cp -f "${TRACE_JSON}" "${LOCAL_TRACE}" 2>/dev/null
    info "Chrome trace 已拷贝到项目根目录: ${LOCAL_TRACE}"
else
    warn "Profile 解析未输出 Chrome trace — 检查上方日志"
fi

# ── 清理本次生成的 profile 原始数据 ────────────────────────────────────
info "清理原始 profile 数据文件..."
rm -f ${PROFILE_DATA_DIR}/raw_profile_*.data ${PROFILE_DATA_DIR}/raw_profile_aicore_*.data ${PROFILE_DATA_DIR}/op_name_map_*.txt ${PROFILE_DATA_DIR}/mk_profile_*.json "${TRACE_JSON}"
clean_device_profile

echo ""
info "全部完成"

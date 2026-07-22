#!/usr/bin/env bash
#
# run_ssh.sh - 远程调试脚本 (SSH key 版)
# 功能: 同步本地代码 -> 远程服务器容器内编译 -> 自动选择空闲设备 -> 运行
# 用法:
#   bash run_ssh.sh [command...]
#
# 参数:
#   command             可选，指定容器内执行的命令/脚本（默认: bash run_demo.sh）
#
# 环境变量:
#   DEMO_NAME           运行示例名称 (默认: blade_add)
#   DEVICE_ID           设备ID (默认: 0)
#   NPU_ID              NPU ID (默认: 0)
#   RSYNC_EXTRA         额外的 rsync 选项
#
# 示例:
#   bash run_ssh.sh                         # 默认: rsync + 编译 + 运行 blade_add
#   bash run_ssh.sh bash run_demo.sh norm_add    # 运行 norm_add
#   bash run_ssh.sh bash run_demo.sh blade_add 0 1   # NPU_ID=1 运行 blade_add
#   bash run_ssh.sh "bash test.sh"          # 执行 test.sh
#   bash run_ssh.sh "ls -la"                # 执行任意命令
#
set -euo pipefail

USER="root"
IP="${IP:-61.47.17.186}"
REMOTE_HOME="${DREMOTE_HOME:-/home/w00595862}"
PROJECT_DIR="megakernel"
DOCKER_CONTAINER_NAME="${DEMO_NAME:-mega_dev_cl}"

GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m'
BOLD='\033[1m'

SSH_OPTS="-o StrictHostKeyChecking=no -o LogLevel=ERROR"

info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; }
step()  { echo; echo -e "${BOLD}=== [$1/$2] $3 ===${NC}"; }

# ── 解析参数 ──────────────────────────────────────────────────────────
# 如果提供了参数，将其作为容器内执行的命令；否则默认执行 run_demo.sh
if [ $# -gt 0 ]; then
    REMOTE_CMD="$*"
fi

# =============================================================
# Step 1: 同步代码到远程
# =============================================================
step 1 3 "同步项目到 ${IP}:${REMOTE_HOME}/${PROJECT_DIR}"

rsync -avzP --delete \
    -e "ssh ${SSH_OPTS}" \
    --exclude='.git' --exclude='build' --exclude='build_docker' \
    --exclude='.claude' --exclude='.vscode' \
    --exclude='output' \
    ${RSYNC_EXTRA:-} \
    ./ "${USER}@${IP}:${REMOTE_HOME}/${PROJECT_DIR}/"

info "同步完成"

# =============================================================
# Step 2: ssh远程执行命令
# =============================================================
step 2 3 "ssh远程执行: ${REMOTE_CMD}"

EXEC_CMD=$(cat << EXEC_SCRIPT
cd "${REMOTE_HOME}/${PROJECT_DIR}"
${REMOTE_CMD}
EXEC_SCRIPT
)

# Run command inside container
ssh ${SSH_OPTS} "${USER}@${IP}" "docker exec -i ${DOCKER_CONTAINER_NAME} /bin/bash -c '${EXEC_CMD}'"
#ssh ${SSH_OPTS} "${USER}@${IP}" "${EXEC_CMD}"
scp ${USER}@${IP}:${REMOTE_HOME}/${PROJECT_DIR}/*_trace.json profile 2>/dev/null || true
rm profile/pk_log_*.log 2>/dev/null || true
scp ${USER}@${IP}:${REMOTE_HOME}/${PROJECT_DIR}/logs/mega_pk_*log.log profile 2>/dev/null || true
echo ""
info "全部完成"

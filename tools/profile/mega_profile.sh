#!/bin/bash

# Usage:
#   bash mega_profile.sh <platform> <dump_dir> <op_log> [op_names]
#
# Args:
#   platform   平台类型，A3/A5
#   dump_dir   用msnpureport dump 原始数据目录，目录下需要有 hisi_logs/raw_profile*
#   op_log     用于解析 opname 的 log 文件路径, 需要dumpOpHandle
#   op_names   可选，手动指定 opname，英文逗号分隔；如果指定则不会从 op_log 解析
#
# Examples:
#   bash mega_profile.sh A5 /path/to/dump_dir /path/to/ophandle.log
#   bash mega_profile.sh A3 /path/to/dump_dir /path/to/ophandle.log gather_v2,rms_norm_forward,matmul_mxfp8

set -e

readonly CUR_DIR=$(cd "$(dirname "$0")"; pwd)

PROJECT_DIR=$(cd "$CUR_DIR/../.." && pwd)

source ${PROJECT_DIR}/set_env.sh

PLATFORM="$1"
DUMP_DIR="$2"
OP_LOG="$3"
OP_NAMES="$4"

if [[ "$1" == "-h" || "$1" == "--help" ]]; then
    grep '^#' "$0" | sed 's/^# //'
    exit 0
fi

if [[ -z "$PLATFORM" ]]; then
    echo "ERROR: platform is required"
    exit 1
fi

if [[ "$PLATFORM" != "A3" && "$PLATFORM" != "A5" ]]; then
    echo "ERROR: invalid platform: $PLATFORM"
    exit 1
fi

if [[ -z "$DUMP_DIR" ]]; then
    echo "ERROR: dump_dir is required"
    exit 1
fi

if [[ ! -d "$DUMP_DIR/hisi_logs" ]]; then
    echo "ERROR: hisi_logs not found: $DUMP_DIR/hisi_logs"
    exit 1
fi

if [[ -z "$OP_NAMES" ]]; then
    if [[ -z "$OP_LOG" ]]; then
        echo "ERROR: op_log is required when op_names is not set"
        exit 1
    fi

    if [[ ! -f "$OP_LOG" ]]; then
        echo "ERROR: op_log not found: $OP_LOG"
        exit 1
    fi
fi

if [ -d ${CUR_DIR}/data ]; then
    rm -rf ${CUR_DIR}/data/raw_profile_*.data
    rm -f  ${CUR_DIR}/data/raw_host_profile*.data
else
    mkdir -p ${CUR_DIR}/data
fi
mkdir -p ${CUR_DIR}/data

# 复制device侧profile原始数据到host侧
#sshpass -p "${MK_DEVICE_OS_PASS}" scp -O -o StrictHostKeyChecking=no HwHiAiUser@${DEVICE_IP}:/tmp/raw_profile* ${CUR_DIR}/data/
cp "${DUMP_DIR}"/hisi_logs/raw_profile* "${CUR_DIR}/data/" -rf

# 复制host侧profile原始数据（host本地生成，无需SCP，按PID分文件避免多实例冲突）
# for f in /tmp/raw_host_profile*.data; do
for f in "${DUMP_DIR}"/hisi_logs/raw_host_profile*.data; do
    [ -f "$f" ] && cp "$f" "${CUR_DIR}/data/"
done

# 从log中的OpHandle获取opname
if [[ -z "$OP_NAMES" ]]; then
    OP_NAMES=$(python3 "${CUR_DIR}/get_opname.py" "$OP_LOG")
fi

op_names=""
if [[ -n "$OP_NAMES" ]]; then
    op_names="--op_names ${OP_NAMES}"
fi

# device侧原始数据转换为json文件，可用mindstudio打开进行泳道图分析
# --platform A3|A5: 选择平台以确定 AICore sys_cnt 频率 (A3=50MHz, A5=1000MHz)
python3 "${CUR_DIR}/to_json.py" --data_path "${CUR_DIR}/data" --platform "${PLATFORM}" ${op_names}

# host侧原始数据转换为json文件，并与device侧合并输出，同时打印分层统计
python3 "${CUR_DIR}/host_to_json.py" --data_path "${CUR_DIR}/data" --analyze --merge

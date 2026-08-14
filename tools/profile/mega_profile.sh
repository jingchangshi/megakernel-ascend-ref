#!/bin/bash

readonly CUR_DIR=$(cd "$(dirname "$0")"; pwd)

PROJECT_DIR=$(cd "$CUR_DIR/../.." && pwd)

source ${PROJECT_DIR}/set_env.sh

if [ -d ${CUR_DIR}/data ]; then
    rm -rf ${CUR_DIR}/data/raw_profile_*.data
    rm -f  ${CUR_DIR}/data/raw_host_profile*.data
else
    mkdir -p ${CUR_DIR}/data
fi
mkdir -p ${CUR_DIR}/data

# 复制device侧profile原始数据到host侧
#sshpass -p "${MK_DEVICE_OS_PASS}" scp -O -o StrictHostKeyChecking=no HwHiAiUser@${DEVICE_IP}:/tmp/raw_profile* ${CUR_DIR}/data/
cp $3/hisi_logs/raw_profile* ${CUR_DIR}/data/ -rf
# 复制host侧profile原始数据（host本地生成，无需SCP，按PID分文件避免多实例冲突）
# for f in /tmp/raw_host_profile*.data; do
for f in $3/hisi_logs/raw_host_profile*.data; do
    [ -f "$f" ] && cp "$f" ${CUR_DIR}/data/
done

# device侧原始数据转换为json文件，可用mindstudio打开进行泳道图分析
# --platform A3|A5: 选择平台以确定 AICore sys_cnt 频率 (A3=50MHz, A5=1000MHz)
PLATFORM="A3"
op_names=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --platform)  PLATFORM="$2"; shift 2 ;;
        --platform=*) PLATFORM="${1#--platform=}"; shift ;;
        *)           op_names=" --op_names $1"; shift ;;
    esac
done

python3 ${CUR_DIR}/to_json.py --data_path ${CUR_DIR}/data --platform ${PLATFORM} $op_names

# host侧原始数据转换为json文件，并与device侧合并输出，同时打印分层统计
python3 ${CUR_DIR}/host_to_json.py --data_path ${CUR_DIR}/data --analyze --merge

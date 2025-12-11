#!/bin/bash

readonly CUR_DIR=$(cd "$(dirname "$0")"; pwd)

PROJECT_DIR=$(cd "$CUR_DIR/../.." && pwd)

export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
. /usr/local/Ascend/ascend-toolkit/set_env.sh
source ${PROJECT_DIR}/mega_env.sh

if [ -d ${CUR_DIR}/data ]; then
    rm -rf ${CUR_DIR}/data/raw_profile_*.data
else
    mkdir -p ${CUR_DIR}/data
fi
mkdir -p ${CUR_DIR}/data

# 复制profile原始数据到host侧
sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no HwHiAiUser@${DEVICE_IP}:/tmp/raw_profile* ${CUR_DIR}/data/
# 原始数据转换为json文件，可用mindstudio打开进行泳道图分析
op_names=""
if [ $# -ge 1 ]; then
    op_names=" --op_names $1"
fi

python3 ${CUR_DIR}/to_json.py --data_path ${CUR_DIR}/data $op_names

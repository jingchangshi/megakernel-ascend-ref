#!/bin/bash

readonly CUR_DIR=$(cd "$(dirname "$0")"; pwd)

PROJECT_DIR=$(cd "$CUR_DIR/../.." && pwd)

BENCHMARK_DIR=${PROJECT_DIR}/benchmark

MEGA_PROFILE_DIR=${PROJECT_DIR}/tools/profile

if [ -d ${BENCHMARK_DIR}/perf_output/data ]; then
    rm -rf ${BENCHMARK_DIR}/perf_output/data/raw_profile_*.data
else
    mkdir -p ${BENCHMARK_DIR}/perf_output/data
fi
mkdir -p ${BENCHMARK_DIR}/perf_output/data

# 复制profile原始数据到host侧
sshpass -p Huawei2012# \
    scp -O -o StrictHostKeyChecking=no HwHiAiUser@${DEVICE_IP}:/tmp/raw_profile* ${BENCHMARK_DIR}/perf_output/data/

# 原始数据转换为json文件，可用mindstudio打开进行泳道图分析
op_names=""
if [ $# -ge 1 ]; then
    op_names=" --op_names $1"
fi

python3 ${MEGA_PROFILE_DIR}/to_json.py --data_path ${BENCHMARK_DIR}/perf_output/data $op_names

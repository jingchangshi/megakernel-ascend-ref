#!/bin/bash
CUR_DIR=$(dirname "$(readlink -f "$0")")

PROJECT_DIR=$(cd "$CUR_DIR/../.." && pwd)

# 设置ascend runtime
# export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
# . /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/ascend-toolkit/8.3.RC1/aarch64-linux/script/set_env.sh
export PATH=/usr/local/Ascend/ascend-toolkit/8.3.RC1/tools/profiler/bin:$PATH

# 设置mega runtime
export LD_LIBRARY_PATH=${PROJECT_DIR}/output/lib:${LD_LIBRARY_PATH}
source ${PROJECT_DIR}/mega_env.sh

# 设置性能测试用变量
export WARM_UP_TIMES=10
export TEST_CYCLE_TIMES=100

sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/lib/libaicpu_manager.so HwHiAiUser@${DEVICE_IP}:~/

if npu-smi info 2>&1 | grep -q "910B"; then
  echo "Found Ascend 910B"
  sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/tools/mod/aic_pt_sig_a2.ko HwHiAiUser@${DEVICE_IP}:~/aic_pt_sig.ko
else
  echo "Found Ascend 910C"
  sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/tools/mod/aic_pt_sig_a3.ko HwHiAiUser@${DEVICE_IP}:~/aic_pt_sig.ko
fi
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'echo Huawei12#$ | su root  -c "insmod aic_pt_sig.ko"'

sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'rm -f /tmp/pk_log.log'

# 删除profile数据
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'rm -rf /tmp/raw_profile*'

EXE_DIR=${PROJECT_DIR}/output/benchmark
# 执行megakernel性能测试
# ${EXE_DIR}/benchmark 0 ${PROJECT_DIR}/benchmark/kernel.json

# 执行常规算子性能测试
OUTPUT_PATH=${PROJECT_DIR}/benchmark/perf_output/standard_kernel_data
mkdir -p ${OUTPUT_PATH}
APP="${EXE_DIR}/benchmark 1 ${PROJECT_DIR}/benchmark/kernel.json"
# 使用msprof op收集性能
msprof op --kernel-name="standard" --launch-count=5000 --output="${OUTPUT_PATH}" "${APP}"
python3 ${PROJECT_DIR}/benchmark/utils/process_data_for_msprof_op.py \
                                            --root ${PROJECT_DIR}/benchmark/perf_output/standard_kernel_data/  \
                                            --runlist ${PROJECT_DIR}/benchmark/perf_output/result.csv \
                                            --json ${PROJECT_DIR}/benchmark/kernel.json
#!/bin/bash
CUR_DIR=$(dirname "$(readlink -f "$0")")

PROJECT_DIR=$(cd "$CUR_DIR/../.." && pwd)


source /usr/local/Ascend/ascend-toolkit/set_env.sh

cd ${PROJECT_DIR}/output/examples/qwen3-30B
source ${PROJECT_DIR}/mega_env.sh

sshpass -p Huawei2012# scp -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/lib/libaicpu_manager.so HwHiAiUser@${DEVICE_IP}:~/

sshpass -p Huawei2012# scp -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/tools/mod/aic_pt_sig.ko HwHiAiUser@${DEVICE_IP}:~/
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'echo Huawei12#$ | su root  -c "insmod aic_pt_sig.ko"'

sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'rm -f /tmp/pk_log.log'
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'rm -f /tmp/raw_profile*'

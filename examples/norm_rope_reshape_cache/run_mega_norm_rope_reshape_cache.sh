#!/bin/bash
CUR_DIR=$(dirname "$(readlink -f "$0")")

PROJECT_DIR=$(cd "$CUR_DIR/../.." && pwd)


source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_PROCESS_LOG_PATH=$(pwd)/p_logs

cd ${PROJECT_DIR}/output/examples/norm_rope_reshape_cache
source ${PROJECT_DIR}/mega_env.sh

sshpass -p Huawei2012# scp -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/lib/libaicpu_manager.so HwHiAiUser@${DEVICE_IP}:~/

sshpass -p Huawei2012# scp -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/mod/aic_pt_sig.ko HwHiAiUser@${DEVICE_IP}:~/
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'echo Huawei12#$ | su root  -c "insmod aic_pt_sig.ko"'
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'rm -f /tmp/pk_log.log'


export LD_LIBRARY_PATH=${PROJECT_DIR}/output/lib:${LD_LIBRARY_PATH}
./norm_rope_demo_exe norm_rope_reshape_cache.o libmix_cb.so /data/

cd -

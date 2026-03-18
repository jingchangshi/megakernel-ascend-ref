#!/bin/bash
CUR_DIR=$(dirname "$(readlink -f "$0")")

PROJECT_DIR=$(cd "$CUR_DIR/../.." && pwd)


export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
. /usr/local/Ascend/ascend-toolkit/set_env.sh

cd ${PROJECT_DIR}/output/examples/grouped_matmul
source ${PROJECT_DIR}/mega_env.sh

sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/lib/libaicpu_manager.so HwHiAiUser@${DEVICE_IP}:~/

sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/tools/mod/aic_pt_sig.ko HwHiAiUser@${DEVICE_IP}:~/
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'echo Huawei12#$ | su root  -c "insmod aic_pt_sig.ko"'

sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'rm -f /tmp/pk_log.log'

export LD_LIBRARY_PATH=${PROJECT_DIR}/output/lib:${LD_LIBRARY_PATH}
#./grouped_matmul_exe tiled_grouped_matmul_op.o libcb.so 512 512 512 128 256
./grouped_matmul_exe tiled_grouped_matmul_op.o libcb.so 8 768 2048 128 1536
cd -

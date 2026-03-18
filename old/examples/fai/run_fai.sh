#!/bin/bash
CUR_DIR=$(dirname "$(readlink -f "$0")")

PROJECT_DIR=$(cd "$CUR_DIR/../.." && pwd)

export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
. /usr/local/Ascend/ascend-toolkit/set_env.sh

cd ${PROJECT_DIR}/output/examples/fai
source ${PROJECT_DIR}/mega_env.sh

# python ${PROJECT_DIR}/examples/fai/gen_data.py 1 1 2048 32 4 128 0 1 bf16 1
python ${PROJECT_DIR}/examples/fai/gen_data.py $1 $2 $3 $4 $5 128 $6 1 half 1

sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/lib/libaicpu_manager.so HwHiAiUser@${DEVICE_IP}:~/

sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/tools/mod/aic_pt_sig.ko HwHiAiUser@${DEVICE_IP}:~/
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'echo Huawei12#$ | su root  -c "insmod aic_pt_sig.ko"'


export LD_LIBRARY_PATH=${PROJECT_DIR}/output/lib:${LD_LIBRARY_PATH}
./fai_exe tiled_fai_op.o libfai_cb.so $1 $2 $3 $4 $5

cd -

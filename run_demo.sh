#!/bin/bash

CUR_PATH=$(readlink -f "$0")

PROJECT_DIR=$(dirname "$CUR_PATH")

export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
. /usr/local/Ascend/ascend-toolkit/set_env.sh

cd output/examples/demo
export DEVICE_ID=1
export DEVICE_IP=192.168.1.$(echo 199-${DEVICE_ID} | bc -q)


sshpass -p Huawei2012# scp -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/lib/libaicpu_manager.so HwHiAiUser@${DEVICE_IP}:~/

sshpass -p Huawei2012# scp -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/mod/aic_pt_sig.ko HwHiAiUser@${DEVICE_IP}:~/
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'echo Huawei12#$ | su root  -c "insmod aic_pt_sig.ko"'


export LD_LIBRARY_PATH=${PROJECT_DIR}/output/lib:${LD_LIBRARY_PATH}
./mega_demo_exe add_custom_op.o libdemo_cb.so

# debug 
# -d: specify source code
# gdb -d ../  --args ./mega_demo_exe add_custom_op.o libdemo_cb.so

cd -
#!/bin/bash
CUR_DIR=$(dirname "$(readlink -f "$0")")

PROJECT_DIR=$(cd "$CUR_DIR/../.." && pwd)

source /usr/local/Ascend/ascend-toolkit/set_env.sh

cd ${PROJECT_DIR}/output/examples/mq
export DEVICE_ID=0
source ${PROJECT_DIR}/mega_env.sh

sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/lib/libaicpu_manager.so HwHiAiUser@${DEVICE_IP}:~/

sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/tools/mod/aic_pt_sig.ko HwHiAiUser@${DEVICE_IP}:~/
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'echo Huawei12#$ | su root  -c "insmod aic_pt_sig.ko"'


export LD_LIBRARY_PATH=${PROJECT_DIR}/output/lib:${LD_LIBRARY_PATH}
export ASCEND_PROCESS_LOG_PATH=/home/wujiahua/plog
#export ASCEND_SLOG_PRINT_TO_STDOUT=1 # print log to terminal(stdout)
export ASCEND_GLOBAL_LOG_LEVEL=0 # error: 3, warning: 2, info: 1, debug:0
rm -rf /home/wujiahua/plog/*
./mega_mq_exe mega_mq_op.o libmega_mq_cb.so
# gdb --args ./mega_mq_exe mega_mq_op.o libmega_mq_cb.so

cd -

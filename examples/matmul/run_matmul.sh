#!/bin/bash
CUR_DIR=$(dirname "$(readlink -f "$0")")

PROJECT_DIR=$(cd "$CUR_DIR/../.." && pwd)


export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
. /usr/local/Ascend/ascend-toolkit/set_env.sh

cd ${PROJECT_DIR}/output/examples/matmul
source ${PROJECT_DIR}/mega_env.sh

sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/lib/libaicpu_manager.so HwHiAiUser@${DEVICE_IP}:~/

if npu-smi info 2>&1 | grep -qi "25.6"; then
  echo "Found HDK25.6.rc1.b010"
  sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/tools/mod/aic_pt_sig_25_6.ko HwHiAiUser@${DEVICE_IP}:~/aic_pt_sig.ko
elif npu-smi info 2>&1 | grep -q "910B"; then
  echo "Found Ascend 910B"
  sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/tools/mod/aic_pt_sig_a2.ko HwHiAiUser@${DEVICE_IP}:~/aic_pt_sig.ko
else
  echo "Found Ascend 910C"
  sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/tools/mod/aic_pt_sig_a3.ko HwHiAiUser@${DEVICE_IP}:~/aic_pt_sig.ko
fi
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'echo Huawei12#$ | su root  -c "insmod aic_pt_sig.ko"'

sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'rm -f /tmp/pk_log.log'

sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'rm -f /tmp/raw_profile*'

export LD_LIBRARY_PATH=${PROJECT_DIR}/output/lib:${LD_LIBRARY_PATH}
# ./matmul_exe tiled_matmul_op.o libmatmul_cb.so tiled_matmul_gate 16 128 2048 16 128 # gate proj
# ./matmul_exe tiled_matmul_op.o libmatmul_cb.so tiled_matmul_o    16 2048 2048 16 480 # o proj
# ./matmul_exe tiled_matmul_op.o libmatmul_cb.so tiled_matmul_qkv  16 2560 2048 16 224 # qkv proj
./matmul_exe tiled_matmul_op.o libmatmul_cb.so tiled_matmul_lm   16 75968 2048 16 1664 # lm head

cd -

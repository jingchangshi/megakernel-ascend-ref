#!/bin/bash
CUR_DIR=$(dirname "$(readlink -f "$0")")

PROJECT_DIR=$(cd "$CUR_DIR/../.." && pwd)


source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/shmem/latest/set_env.sh

cd ${PROJECT_DIR}/output/examples/qwen3-30B
source ${PROJECT_DIR}/mega_env.sh

sshpass -p Huawei2012# scp -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/lib/libaicpu_manager.so HwHiAiUser@${DEVICE_IP}:~/

sshpass -p Huawei2012# scp -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/tools/mod/aic_pt_sig.ko HwHiAiUser@${DEVICE_IP}:~/
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'echo Huawei12#$ | su root  -c "insmod aic_pt_sig.ko"'

sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'rm -f /tmp/pk_log.log'
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'rm -f /tmp/raw_profile*'
echo "DEVICE_IP_2 ${DEVICE_IP_2}"
sshpass -p Huawei2012# scp -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/lib/libaicpu_manager.so HwHiAiUser@${DEVICE_IP_2}:~/

sshpass -p Huawei2012# scp -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/tools/mod/aic_pt_sig.ko HwHiAiUser@${DEVICE_IP_2}:~/
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP_2 'echo Huawei12#$ | su root  -c "insmod aic_pt_sig.ko"'

sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP_2 'rm -f /tmp/pk_log.log'
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP_2 'rm -f /tmp/raw_profile*'

export LD_LIBRARY_PATH=${PROJECT_DIR}/output/lib:${LD_LIBRARY_PATH}
# 单核测试
pkill -9 test_qwen3_30B
./test_qwen3_30B moe_init_routing.o libqwen3-30B_cb.so 16 8 2048 1536 ${PROJECT_DIR}/examples/qwen3-30B/golden_data 3 3 100 0 2 $((DEVICE_ID + 1)) &  #tilingkey = 0
./test_qwen3_30B moe_init_routing.o libqwen3-30B_cb.so 16 8 2048 1536 ${PROJECT_DIR}/examples/qwen3-30B/golden_data 3 3 100 1 2 ${DEVICE_ID}  #tilingkey = 0
# ./test_moe moe_init_routing.o libmoe_cb.so 8 0 case0 8 2 5120      #tilingkey = 0
# ./test_moe moe_init_routing.o libmoe_init_cb.so 8 0 case0 4096 40 8    #tilingkey = 4
# ./test_moe moe_init_routing.o libmoe_cb.so 1 0 case0 1 48 1024    #tilingkey = 0
# ./test_moe moe_init_routing.o libmoe_cb.so 20 0 case0 20 20 44321 #tilingkey = 1
# ./test_moe moe_init_routing.o libmoe_init_cb.so 2 3 case0

# 多核测试
# ./test_moe_init moe_init_routing.o libmoe_init_cb.so 8 4 case1
# gdb --args ./test_moe_init moe_init_routing.o libmoe_init_cb.so

cd -

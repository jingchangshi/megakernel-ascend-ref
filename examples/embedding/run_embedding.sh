#!/bin/bash
CUR_DIR=$(dirname "$(readlink -f "$0")")
PROJECT_DIR=$(cd "$CUR_DIR/../.." && pwd)
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
echo $PROJECT_DIR
. /usr/local/Ascend/ascend-toolkit/set_env.sh
cd ${PROJECT_DIR}/output/examples/embedding
echo $PWD
source ${PROJECT_DIR}/mega_env.sh
sshpass -p Huawei2012# scp -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/lib/libaicpu_manager.so HwHiAiUser@${DEVICE_IP}:~/
sshpass -p Huawei2012# scp -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/tools/mod/aic_pt_sig.ko HwHiAiUser@${DEVICE_IP}:~/
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'echo Huawei12#$ | su root  -c "insmod aic_pt_sig.ko"'
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'rm /tmp/pk_log.log'
export LD_LIBRARY_PATH=${PROJECT_DIR}/output/lib:${LD_LIBRARY_PATH}
python ../../../examples/embedding/gen_data.py 16 1 151936 2048 ../../../data
# gdb --args 
./emb_exe 16 1 2048 151936
cd -
# uint64_t batch_size = std::stoi(argv[1]);
# uint64_t seq_len = std::stoi(argv[2]);
# uint64_t hidden_size = std::stoi(argv[3]);
# uint64_t vocab_size = std::stoi(argv[4]);

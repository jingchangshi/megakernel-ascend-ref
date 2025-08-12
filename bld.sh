#!/bin/bash
DEVICE_ID=0
DEVICE_IP=192.168.1.$(echo 199-${DEVICE_ID} | bc -q)
dev_cmd(){
  sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP "$@"
}

. /usr/local/Ascend/ascend-toolkit/set_env.sh

# build megakernel
ccec -g -O0 -fPIC -shared --cce-aicore-arch=dav-c220-vec -xcce -std=c++17  \
-I"/usr/local/Ascend/ascend-toolkit/latest/acllib/include" \
-I"/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw" \
-I"/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw/impl" \
-I"/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw/interface" \
-I"/usr/local/Ascend/ascend-toolkit/latest/tools/tikicpulib/lib/include"  \
-I"/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include"  \
-I"/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include/experiment/msprof" \
megakernel.cpp -o libmega.so \
-L /usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64 -lascendcl -lstdc++ -lruntime

ccec -g -O0 --cce-aicore-arch=dav-c220-vec -xcce -std=c++17  \
-I"/usr/local/Ascend/ascend-toolkit/latest/acllib/include" \
-I"/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw" \
-I"/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw/impl" \
-I"/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw/interface" \
-I"/usr/local/Ascend/ascend-toolkit/latest/tools/tikicpulib/lib/include"  \
-I"/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include"  \
-I"/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include/experiment/msprof" \
test.cpp \
-L /usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64 -lascendcl -lstdc++ -lruntime -L . -lmega &&
gcc -fPIC -shared test_lib.c -o test_lib.so &&
sshpass -p Huawei2012# scp -o StrictHostKeyChecking=no ./test_lib.so HwHiAiUser@${DEVICE_IP}:~/ &&
 ./a.out

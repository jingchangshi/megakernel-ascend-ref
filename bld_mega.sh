#!/bin/bash
. /usr/local/Ascend/ascend-toolkit/set_env.sh

# build aic/aiv
AICORE_FLAGS="
-c -O0 -g -x cce -std=c++17
    --cce-aicore-only
    -fno-finite-loops
    -mllvm -cce-aicore-stack-size=0x8000
    -mllvm -cce-aicore-function-stack-size=0x8000
    -mllvm -cce-aicore-record-overflow=false
    -mllvm -cce-aicore-addr-transform
    -mllvm -cce-aicore-dcci-insert-for-scalar=false
    -D__MIX__
    -I/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw
    -I/usr/local/Ascend/ascend-toolkit/latest/acllib/include
    -I/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw/impl
    -I/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw/interface
"
ccec ${AICORE_FLAGS} -D__AIC__ --cce-aicore-arch=dav-c220-cube -o kernel_aic.o aicore.cpp
ccec ${AICORE_FLAGS} -D__AIV__ --cce-aicore-arch=dav-c220-vec -o kernel_aiv.o aicore.cpp
ld.lld -m aicorelinux -Ttext=0 -static -n -o  kernel.o kernel_aic.o kernel_aiv.o
ld -r -b binary -o kernel_host.o kernel.o

# build libmega.so
g++ -g -O0 -fPIC -std=c++17  \
-I"/usr/local/Ascend/ascend-toolkit/latest/tools/tikicpulib/lib/include"  \
-I"/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include"  \
-I"/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include/experiment/msprof" \
-L"/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64" \
 -o libmega_cpu.o -c megakernel.cpp


ld -shared -o libmega.so libmega_cpu.o kernel_host.o \
-L /usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64 \
-L /usr/lib/gcc/aarch64-linux-gnu/10.3.1 \
-L /usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64 \
-lascendcl -lstdc++ -lruntime

# build card testlib
g++ -fPIC -shared test_lib.cpp -o test_lib.so &&
sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ./test_lib.so HwHiAiUser@${DEVICE_IP}:~/

#build ko
sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no mod/aic_pt_sig.ko HwHiAiUser@${DEVICE_IP}:~/
sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'echo Huawei12#$ | su root  -c "insmod aic_pt_sig.ko"'
echo
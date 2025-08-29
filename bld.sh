#!/bin/bash

readonly CURRENT_PATH=$(cd "$(dirname "$0")"; pwd)
source ${CURRENT_PATH}/mega_env.sh
dev_cmd(){
  sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP "$@"
}

. /usr/local/Ascend/ascend-toolkit/set_env.sh

# build megakernel
bash bld_mega.sh

# build cb
gcc -fPIC -shared cb.cpp -o libcb.so

# build add_test.cpp
#cd old
#bash bld_test.sh
#cd -

#build a.out
#LD_LIBRARY_PATH=/home/yhm/mega_demo/runtime/build/feature:$LD_LIBRARY_PATH
ccec -g -O0 --cce-aicore-arch=dav-c220-vec -xcce -std=c++17  \
-I"/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include"  \
-I"/usr/local/Ascend/ascend-toolkit/latest/tools/tikicpulib/lib/include"  \
-I"/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include/experiment/msprof" \
test.cpp -L /usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64 -lascendcl -lruntime -lstdc++ -L . -lmega &&  ./a.out


#LD_LIBRARY_PATH=/home/yhm/mega_demo/runtime/build/feature:$LD_LIBRARY_PATH ./a.out
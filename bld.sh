#!/bin/bash

readonly CURRENT_PATH=$(cd "$(dirname "$0")"; pwd)
source ${CURRENT_PATH}/mega_env.sh
dev_cmd(){
  sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP "$@"
}

M=$1
N=$2
K=$3

. /usr/local/Ascend/ascend-toolkit/set_env.sh

# build megakernel
#bash bld_mega.sh

pushd ./kernels > /dev/null
bash bld_test.sh ${M} ${N} ${K}
popd > /dev/null

# build cb
gcc -fPIC -DMatrixM=${M} -DMatrixN=${N} -DMatrixK=${K} -shared cb.cpp -o libcb.so

# build add_test.cpp
#cd old
#bash bld_test.sh
#cd -

sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'rm /tmp/pk_log.log'

#build a.out
#LD_LIBRARY_PATH=/home/yhm/mega_demo/runtime/build/feature:$LD_LIBRARY_PATH
ccec -g -O0 --cce-aicore-arch=dav-c220-vec -x cce -std=c++17  \
-I/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include  \
-I/usr/local/Ascend/ascend-toolkit/latest/tools/tikicpulib/lib/include  \
-I/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include/experiment/msprof \
-I/home/l00944123/clion_mega_proj/kernels/catlass-mk/3rdparty/catlass/include \
-I/home/l00944123/clion_mega_proj/kernels/catlass-mk/3rdparty/catlass/examples/common \
-I/usr/local/Ascend/ascend-toolkit/latest/include/ascendc/basic_api \
-I/usr/local/Ascend/ascend-toolkit/8.0.RC1/aarch64-linux/ascendc/include/basic_api/impl \
-DMatrixM=${M} -DMatrixN=${N} -DMatrixK=${K} \
test.cpp -L/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64 -lnnopbase -lascendcl -lruntime -lstdc++ -L. -lmega &&  ./a.out


#LD_LIBRARY_PATH=/home/yhm/mega_demo/runtime/build/feature:$LD_LIBRARY_PATH ./a.out
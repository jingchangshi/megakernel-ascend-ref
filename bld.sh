#!/bin/bash

readonly CURRENT_PATH=$(cd "$(dirname "$0")"; pwd)
source ${CURRENT_PATH}/mega_env.sh
dev_cmd(){
  sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP "$@"
}

M=${1:-1024}
N=${2:-1024}
K=${3:-1024}
TI=${4:-256}
TJ=${5:-512}

. /usr/local/Ascend/ascend-toolkit/set_env.sh

# build megakernel
bash bld_mega.sh

# build kernels
pushd ./kernels > /dev/null
bash bld_kernels.sh
popd > /dev/null

# build cb
gcc -fPIC -shared cb.cpp -DMatrixM=${M} -DMatrixN=${N} -DMatrixTI=${TI} -DMatrixTJ=${TJ} -o libcb.so

sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'rm -f /tmp/pk_log.log'

#build a.out
#LD_LIBRARY_PATH=/home/yhm/mega_demo/runtime/build/feature:$LD_LIBRARY_PATH
ccec -g -O0 --cce-aicore-arch=dav-c220-vec -x cce -std=c++17  \
-I/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include  \
-I/usr/local/Ascend/ascend-toolkit/latest/tools/tikicpulib/lib/include  \
-I/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include/experiment/msprof \
-I./kernels/catlass-mk/3rdparty/catlass/include \
-I./kernels/catlass-mk/3rdparty/catlass/examples/common \
-DMatrixM=${M} -DMatrixN=${N} -DMatrixK=${K} -DMatrixTI=${TI} -DMatrixTJ=${TJ} \
test.cpp -L/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64 -lnnopbase -lascendcl -lruntime -lstdc++ -L. -lmega &&  ./a.out


#LD_LIBRARY_PATH=/home/yhm/mega_demo/runtime/build/feature:$LD_LIBRARY_PATH ./a.out
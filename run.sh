#!/bin/bash

export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
. /usr/local/Ascend/ascend-toolkit/set_env.sh

cd build
export DEVICE_ID=1
export DEVICE_IP=192.168.1.$(echo 199-${DEVICE_ID} | bc -q)

./a.out kernel_test.o libcb.so

# debug 
# -d: specify source code
gdb -d ../  --args ./a.out kernel_test.o libcb.so

cd -


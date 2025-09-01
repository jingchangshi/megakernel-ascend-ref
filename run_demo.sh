#!/bin/bash

CUR_PATH=$(readlink -f "$0")

PROJECT_DIR=$(dirname "$CUR_PATH")

echo ${PROJECT_DIR}
exit 1

export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
. /usr/local/Ascend/ascend-toolkit/set_env.sh

cd output/examples/demo
export DEVICE_ID=1
export DEVICE_IP=192.168.1.$(echo 199-${DEVICE_ID} | bc -q)

export LD_LIBRARY_PATH=${PROJECT_DIR}/output/lib:${LD_LIBRARY_PATH}
./mega_demo_exe add_custom_op.o libdemo_cb.so

# debug 
# -d: specify source code
# gdb -d ../  --args ./mega_demo_exe add_custom_op.o libdemo_cb.so

cd -

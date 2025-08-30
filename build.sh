#!/bin/bash
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
. /usr/local/Ascend/ascend-toolkit/set_env.sh

rm -rf build
mkdir build
cd build

cmake .. -DASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME}

# cmake --build . --target build_demo  

# cmake --build . --target build_kernel_host 

# cmake --build . --target build_libmega 

# cmake --build . --target build_test_lib  

# cmake --build . --target build_libcb  

# cmake --build . --target build_kernel_test  

# cmake --build . --target build_a_out  

cmake --build .

cd -

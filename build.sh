#!/bin/bash
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
. /usr/local/Ascend/ascend-toolkit/set_env.sh

rm -rf build
mkdir build
cd build

cmake .. -DASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME}

cmake --build . 
# cmake --build . --verbose # debug build process
cmake --install .

cd -

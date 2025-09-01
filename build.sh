#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

rm -rf build
mkdir build
cd build

cmake .. -DASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME}

cmake --build . 
# cmake --build . --verbose # debug build process
cmake --install .

cd -

#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

rm -rf build
rm -rf output
mkdir build
cd build

cmake .. -DASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME}

cmake --build . -j128
# cmake --build . --verbose # debug build process
cmake --install .

cd -

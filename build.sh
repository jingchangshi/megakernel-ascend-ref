#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
readonly CURRENT_PATH=$(cd "$(dirname "$0")"; pwd)
source ${CURRENT_PATH}/mega_env.sh

rm -rf build
rm -rf output
mkdir build
cd build

cmake .. -DASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME}

cmake --build . -j128
# cmake --build . --verbose # debug build process
cmake --install .

cd -

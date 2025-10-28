#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
readonly CURRENT_PATH=$(cd "$(dirname "$0")"; pwd)
source ${CURRENT_PATH}/mega_env.sh

echo "bash build.sh BUILD_KERNELS"
echo "BUILD_KERNELS is OFF or ON"
BUILD_KERNELS=${1:-ON}
if [ ${BUILD_KERNELS} = "ON" ]; then
rm -rf build
rm -rf output
mkdir build
cd build
cmake .. -DASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME}
else
  cd build
  cmake .. -DASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME} -DBUILD_KERNELS=OFF
fi

cmake --build . -j128
# cmake --build . --verbose # debug build process
cmake --install .

cd -

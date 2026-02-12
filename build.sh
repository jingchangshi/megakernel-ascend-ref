#!/bin/bash
ifconfig endvnic 192.168.1.100 #开启虚拟网口
if gcc --version | grep -q "10.3."; then
  echo "Found gcc 10.3."
else
  export PATH=/home/cmake-3.22.0-home/bin:$PATH
  export PATH=/home/gcc-10.3.0-home/bin:$PATH
  export LD_LIBRARY_PATH=/home/gcc-10.3.0-home/lib64:$LD_LIBRARY_PATH
  if gcc --version | grep -q "10.3."; then
    echo "Found gcc 10.3."
    else
      echo "No gcc 10.3., build failed"
  fi
fi
source /usr/local/Ascend/ascend-toolkit/set_env.sh
readonly CURRENT_PATH=$(cd "$(dirname "$0")"; pwd)
source ${CURRENT_PATH}/mega_env.sh
export ASCEND_DRIVER_HOME=/usr/local/Ascend/driver

echo "bash build.sh BUILD_KERNELS"
echo "BUILD_KERNELS is OFF or ON"
BUILD_KERNELS=${1:-ON}
if [ ${BUILD_KERNELS} = "ON" ]; then
rm -rf build
rm -rf output
mkdir build
cd build
cmake .. -DASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME} -DASCEND_DRIVER_HOME=${ASCEND_DRIVER_HOME} -Dpybind11_DIR="$(python3 -c 'import pybind11; print(pybind11.get_cmake_dir())')"
else
  cd build
  cmake .. -DASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME} -DBUILD_KERNELS=OFF
fi

cmake --build . -j128
# cmake --build . --verbose # debug build process
cmake --install .

cd -

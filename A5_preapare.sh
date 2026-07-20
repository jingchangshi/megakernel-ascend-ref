# A5 当前只适配了gather_v2单算子，其余的算子以及demo、model都没有适配，因此不能放开编译，否则会报错，建议适配完成再放开。

export ENABLE_PLATFORM_A5=ON
sed -i 's/^export NPU_ID=".*"/export NPU_ID="3"/' set_env.sh
sed -i 's/^export DEVICE_ID=".*"/export DEVICE_ID="3"/' set_env.sh
sed -i 's#export CANN_DIR="[^"]*"#export CANN_DIR="/home/c30083600/Ascend/cann-9.1.0"#g' set_env.sh
sed -i 's#export SHMEM_HOME_PATH="[^"]*"#export SHMEM_HOME_PATH="/usr/local/Ascend/shmem/latest"#g' set_env.sh
sed -i '/add_subdirectory(models)/s/^/# /' ./examples/CMakeLists.txt
sed -i '/add_subdirectory(demo)/s/^/# /' ./examples/CMakeLists.txt
source set_env.sh
source $CANN_DIR/set_env.sh
source ${SHMEM_HOME_PATH}/set_env.sh

# set -x

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=${SCRIPT_DIR}/output/lib:${LD_LIBRARY_PATH}
export LD_LIBRARY_PATH=${SCRIPT_DIR}/output/examples/qwen3-30B:${LD_LIBRARY_PATH}
export PYTHONPATH=${SCRIPT_DIR}/output/examples/qwen3-30B/:${PYTHONPATH}
source /usr/local/Ascend/shmem/latest/set_env.sh
export MEGA_KERNEL_HOME=${SCRIPT_DIR}/output

echo ${SCRIPT_DIR}

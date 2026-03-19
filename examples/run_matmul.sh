export DEVICE_ID="${DEVICE_ID:-5}"
export DEVICE_IP=192.168.1.$(echo 199-${DEVICE_ID} | bc -q)

export ENABLE_PROFILE=OFF
export ENABLE_PROFILE_AICORE=OFF
export ENABLE_PLATFORM_A3=ON

export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest
. /usr/local/Ascend/ascend-toolkit/set_env.sh

sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no /home/l00944123/megakernel_remote/output/lib/libaicpu_manager.so HwHiAiUser@${DEVICE_IP}:~/
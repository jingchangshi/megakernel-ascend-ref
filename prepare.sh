#!/bin/bash

export LC_ALL=C.UTF-8
export LANG=C.UTF-8

sed -i '/^[^#]/s/GSSAPIAuthentication\s*yes/GSSAPIAuthentication no/' /etc/ssh/ssh_config

export DEVICE_ID="${DEVICE_ID:-5}"
export DEVICE_IP=192.168.1.$(echo 199-${DEVICE_ID} | bc -q)

# PROJECT_DIR=$(dirname "$(readlink -f "$0")")

echo "prepare for device $DEVICE_ID, IP=$DEVICE_IP"

dev_cmd(){
  sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP "$@"
}

# upload fake
# (cd ${PROJECT_DIR}/output &&
# sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ./aicpu_scheduler ./sha256sum HwHiAiUser@${DEVICE_IP}:~/ &&
# dev_cmd 'if [ -e "/var/aicpu_scheduler.exe" ]; then echo "aicpu_scheduler.exe exist"; else  echo Huawei12#$ | su root  -c "mv /var/aicpu_scheduler /var/aicpu_scheduler.exe" ; fi' &&
# dev_cmd 'if [ -e "/usr/sbin/sha256sum.exe" ]; then echo "sha256sum.exe exist"; else  echo Huawei12#$ | su root  -c "mv /usr/sbin/sha256sum /usr/sbin/sha256sum.exe" ; fi'
# dev_cmd 'echo Huawei12#$ | su root  -c "mv -f /home/HwHiAiUser/aicpu_scheduler /var/ ; cd /var ; chmod 550 aicpu_scheduler"' &&
# dev_cmd 'echo Huawei12#$ | su root  -c "mv -f /home/HwHiAiUser/sha256sum /usr/sbin/ ; cd /usr/sbin ; chmod 777 sha256sum"'
# )

# if npu-smi info 2>&1 | grep -qi "25.6"; then
#   echo "Found HDK25.6.rc1.b010"
#   sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/tools/mod/aic_pt_sig_25_6.ko HwHiAiUser@${DEVICE_IP}:~/aic_pt_sig.ko
# elif npu-smi info 2>&1 | grep -q "910B"; then
#   echo "Found Ascend 910B"
#   sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/tools/mod/aic_pt_sig_a2.ko HwHiAiUser@${DEVICE_IP}:~/aic_pt_sig.ko
# else
#   echo "Found Ascend 910C"
#   sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/tools/mod/aic_pt_sig_a3.ko HwHiAiUser@${DEVICE_IP}:~/aic_pt_sig.ko
# fi

#sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'echo Huawei12#$ | su root  -c "insmod aic_pt_sig.ko"'

#sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/libaicpu_manager.so HwHiAiUser@${DEVICE_IP}:~/


#CANN_DIR=/home/z00963898/Ascend/cann/
source ${CANN_DIR}/set_env.sh

echo "start no ko"
pwd
mkdir ./output/aicpu_kernels_device
cp -rf ./output/libaicpu_manager.so ./output/aicpu_kernels_device/
cd ./output/
tar -zcvf Ascend-aicpu_pk.tar.gz aicpu_kernels_device
cd -
cp -rf ./output/Ascend-aicpu_pk.tar.gz ${CANN_DIR}/compat/
 
# File to modify
INI_FILE="${CANN_DIR}/conf/ascend_package_load.ini"
# Check if file exists
if [ -f "$INI_FILE" ]; then
  if grep -q "name:Ascend-aicpu_pk.tar.gz" "$INI_FILE"; then
    echo "Ascend-aicpu_pk.tar.gz already exists in $INI_FILE, skipping"
  else
    # Ensure file ends with a newline before appending
    [ -n "$(tail -c1 "$INI_FILE")" ] && echo >> "$INI_FILE"
    # Append the Ascend-aicpu_pk.tar.gz package configuration name:Ascend-aicpu_pk.tar.gz
# 内容根据 ascend_package_load.ini中是否包含load_as_per_soc:false确认内容
# name:Ascend-aicpu_pk.tar.gz
# install_path:2
# optional:true
# package_path:compat
# load_as_per_soc:false
    cat >> "$INI_FILE" << 'EOF'
name:Ascend-aicpu_pk.tar.gz
install_path:2
optional:true
package_path:compat
EOF
  fi
  npu-smi info
  echo ${NPU_ID}
  npu-smi info -t custom-op-secverify-enable -i ${NPU_ID}
  npu-smi info -t custom-op-secverify-mode -i ${NPU_ID}
  npu-smi set -t custom-op-secverify-enable -i ${NPU_ID} -d 1  # 0卡使能验签开关
  npu-smi set -t custom-op-secverify-mode -i ${NPU_ID} -d 0  # 0卡关闭验签
  echo "Successfully appended Ascend-aiccpu_pk.tar.gz configuration to $INI_FILE"
else
  echo "Warning: $INI_FILE not found, skipping package registration"
fi

export MEGA_KERNEL_DIR=${PROJECT_DIR}
export LD_LIBRARY_PATH=${PROJECT_DIR}/output/:${PROJECT_DIR}/output/lib/:${LD_LIBRARY_PATH}
export MEGA_KERNEL_HOME=${PROJECT_DIR}/output

cd -
cd -
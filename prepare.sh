#!/bin/bash

export LC_ALL=C.UTF-8
export LANG=C.UTF-8

sed -i '/^[^#]/s/GSSAPIAuthentication\s*yes/GSSAPIAuthentication no/' /etc/ssh/ssh_config

export DEVICE_ID="${DEVICE_ID:-5}"
export DEVICE_IP=192.168.1.$(echo 199-${DEVICE_ID} | bc -q)

PROJECT_DIR=$(dirname "$(readlink -f "$0")")

echo "prepare for device $DEVICE_ID, IP=$DEVICE_IP"

dev_cmd(){
  sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP "$@"
}

# upload fake
(cd ${PROJECT_DIR}/output &&
sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ./aicpu_scheduler ./sha256sum HwHiAiUser@${DEVICE_IP}:~/ &&
dev_cmd 'if [ -e "/var/aicpu_scheduler.exe" ]; then echo "aicpu_scheduler.exe exist"; else  echo Huawei12#$ | su root  -c "mv /var/aicpu_scheduler /var/aicpu_scheduler.exe" ; fi' &&
dev_cmd 'if [ -e "/usr/sbin/sha256sum.exe" ]; then echo "sha256sum.exe exist"; else  echo Huawei12#$ | su root  -c "mv /usr/sbin/sha256sum /usr/sbin/sha256sum.exe" ; fi'
dev_cmd 'echo Huawei12#$ | su root  -c "mv -f /home/HwHiAiUser/aicpu_scheduler /var/ ; cd /var ; chmod 550 aicpu_scheduler"' &&
dev_cmd 'echo Huawei12#$ | su root  -c "mv -f /home/HwHiAiUser/sha256sum /usr/sbin/ ; cd /usr/sbin ; chmod 777 sha256sum"'
)

if npu-smi info 2>&1 | grep -qi "25.6"; then
  echo "Found HDK25.6.rc1.b010"
  sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/tools/mod/aic_pt_sig_25_6.ko HwHiAiUser@${DEVICE_IP}:~/aic_pt_sig.ko
elif npu-smi info 2>&1 | grep -q "910B"; then
  echo "Found Ascend 910B"
  sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/tools/mod/aic_pt_sig_a2.ko HwHiAiUser@${DEVICE_IP}:~/aic_pt_sig.ko
else
  echo "Found Ascend 910C"
  sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/tools/mod/aic_pt_sig_a3.ko HwHiAiUser@${DEVICE_IP}:~/aic_pt_sig.ko
fi

sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP 'echo Huawei12#$ | su root  -c "insmod aic_pt_sig.ko"'

sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ${PROJECT_DIR}/output/libaicpu_manager.so HwHiAiUser@${DEVICE_IP}:~/
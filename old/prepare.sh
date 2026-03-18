#!/bin/bash
#set -x
export LC_ALL=C.UTF-8
export LANG=C.UTF-8

sed -i '/^[^#]/s/GSSAPIAuthentication\s*yes/GSSAPIAuthentication no/' /etc/ssh/ssh_config

readonly CURRENT_PATH=$(cd "$(dirname "$0")"; pwd)
source ${CURRENT_PATH}/mega_env.sh

CUR_PATH=$(readlink -f "$0")

PROJECT_DIR=$(dirname "$CUR_PATH")

echo "prepare for device $DEVICE_ID, IP=$DEVICE_IP"

dev_cmd(){
  sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP "$@"
}

# upload fake
(cd ${PROJECT_DIR}/output/tools/fake &&
sshpass -p Huawei2012# scp -O -o StrictHostKeyChecking=no ./aicpu_scheduler ./sha256sum HwHiAiUser@${DEVICE_IP}:~/ &&
dev_cmd 'if [ -e "/var/aicpu_scheduler.exe" ]; then echo "aicpu_scheduler.exe exist"; else  echo Huawei12#$ | su root  -c "mv /var/aicpu_scheduler /var/aicpu_scheduler.exe" ; fi' &&
dev_cmd 'if [ -e "/usr/sbin/sha256sum.exe" ]; then echo "sha256sum.exe exist"; else  echo Huawei12#$ | su root  -c "mv /usr/sbin/sha256sum /usr/sbin/sha256sum.exe" ; fi'
dev_cmd 'echo Huawei12#$ | su root  -c "mv -f /home/HwHiAiUser/aicpu_scheduler /var/ ; cd /var ; chmod 550 aicpu_scheduler"' &&
dev_cmd 'echo Huawei12#$ | su root  -c "mv -f /home/HwHiAiUser/sha256sum /usr/sbin/ ; cd /usr/sbin ; chmod 777 sha256sum"'
)

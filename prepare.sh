#!/bin/bash
#set -x

readonly CURRENT_PATH=$(cd "$(dirname "$0")"; pwd)
source ${CURRENT_PATH}/mega_env.sh

echo "prepare for device $DEVICE_ID, IP=$DEVICE_IP"

dev_cmd(){
  sshpass -p Huawei2012# ssh -o StrictHostKeyChecking=no HwHiAiUser@$DEVICE_IP "$@"
}

# upload fake
(cd fake && g++ aicpu_scheduler.c -o aicpu_scheduler &&
g++ sha256sum.c -o sha256sum &&
sshpass -p Huawei2012# scp -o StrictHostKeyChecking=no ./aicpu_scheduler ./sha256sum HwHiAiUser@${DEVICE_IP}:~/ &&
dev_cmd 'if [ -e "/var/aicpu_scheduler.exe" ]; then echo "aicpu_scheduler.exe exist"; else  echo Huawei12#$ | su root  -c "mv /var/aicpu_scheduler /var/aicpu_scheduler.exe" ; fi' &&
dev_cmd 'if [ -e "/usr/sbin/sha256sum.exe" ]; then echo "sha256sum.exe exist"; else  echo Huawei12#$ | su root  -c "mv /usr/sbin/sha256sum /usr/sbin/sha256sum.exe" ; fi'
dev_cmd 'echo Huawei12#$ | su root  -c "mv -f /home/HwHiAiUser/aicpu_scheduler /var/ ; cd /var ; chmod 550 aicpu_scheduler"' &&
dev_cmd 'echo Huawei12#$ | su root  -c "mv -f /home/HwHiAiUser/sha256sum /usr/sbin/ ; cd /usr/sbin ; chmod 777 sha256sum"'
)
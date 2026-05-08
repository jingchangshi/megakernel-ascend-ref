#!/bin/bash

# Main Environment Variables of MegaKernel
export DEVICE_ID="${DEVICE_ID:-5}"
#"${DEVICE_ID:-5}"
export DEVICE_IP=192.168.1.$(echo 199-${DEVICE_ID} | bc -q)

export DEVICE_IP_2=192.168.1.$(echo 199-$((DEVICE_ID + 1))| bc -q)

export ENABLE_PROFILE=ON
export ENABLE_PROFILE_AICORE=ON
export ENABLE_PLATFORM_A3=ON

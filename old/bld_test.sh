#!/bin/bash
. /usr/local/Ascend/ascend-toolkit/set_env.sh

# build aic/aiv
AICORE_FLAGS="
-c -O0 -g -x cce -std=c++17
    --cce-aicore-only
    -I/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw
    -I/usr/local/Ascend/ascend-toolkit/latest/acllib/include
    -I/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw/impl
    -I/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw/interface
"
ccec ${AICORE_FLAGS} --cce-aicore-arch=dav-c220-cube -o kernel_test.o add_test.cpp
#!/bin/bash
. /usr/local/Ascend/ascend-toolkit/set_env.sh

# build aic/aiv
AICORE_FLAGS="
-c -O2 -g -x cce -std=c++17
    --cce-aicore-only
    -I/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw
    -I/usr/local/Ascend/ascend-toolkit/latest/acllib/include
    -I/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw/impl
    -I/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw/interface
    -I/home/l00944123/clion_mega_proj/kernels/catlass-mk/3rdparty/catlass/include
"
ccec ${AICORE_FLAGS} --cce-aicore-arch=dav-c220-cube -o up_proj.o up_proj.cpp
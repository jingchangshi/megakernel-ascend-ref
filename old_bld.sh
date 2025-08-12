#!/bin/bash

. /usr/local/Ascend/ascend-toolkit/set_env.sh

ccec -g -O0 --cce-aicore-arch=dav-c220-vec -xcce -std=c++17  \
-I"/usr/local/Ascend/ascend-toolkit/latest/acllib/include" \
-I"/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw" \
-I"/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw/impl" \
-I"/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcpp/tikcfw/interface" \
-I"/usr/local/Ascend/ascend-toolkit/latest/tools/tikicpulib/lib/include"  \
-I"/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include"  \
-I"/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include/experiment/msprof" \
test.cpp \
-L /usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64 -lascendcl -lstdc++ -lruntime \
&& \
gcc -fPIC -shared test_lib.c -o test_lib.so &&\
bpftrace -e '
u:/usr/local/Ascend/ascend-toolkit/latest/lib64/libruntime.so:rtAicpuKernelLaunchExWithArgs{
        printf("---->rtAicpu kernel launch\n");
}
u:/usr/local/Ascend/ascend-toolkit/8.2.RC1.alpha003/aarch64-linux/lib64/libruntime_v100.so:_ZN3cce7runtime7Context25LaunchCpuKernelExWithArgsEjPK16tagRtAicpuArgsExPNS0_6StreamEjj{
        printf("---->LaunchCpuKernelExWithArgs\n");
}

u:/usr/local/Ascend/ascend-toolkit/8.2.RC1.alpha003/aarch64-linux/lib64/libruntime_v100.so:_ZN3cce7runtime12UmaArgLoader19LoadCpuKernelArgsExEPK16tagRtAicpuArgsExPNS0_6StreamEPNS0_15ArgLoaderResultE{
        printf("---->   LoadCpuKernelArgsEx\n");
}

u:/usr/local/Ascend/ascend-toolkit/8.2.RC1.alpha003/aarch64-linux/lib64/libruntime_v100.so:_ZN3cce7runtime6Engine10SubmitTaskEPNS0_15tagTaskInfoStruEPji{
        //printf("---->SubmitTask\n");
}

u:/usr/local/Ascend/ascend-toolkit/8.2.RC1.alpha003/aarch64-linux/lib64/libruntime_v100.so:_ZN3cce7runtime6Engine16SubmitTaskNormalEPNS0_15tagTaskInfoStruEPj{
        printf("---->   SubmitTaskNormal\n");
}


' -c ./a.out

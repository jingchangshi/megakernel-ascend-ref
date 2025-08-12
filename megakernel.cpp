#include "megakernel.h"
#include <experiment/runtime/runtime/kernel.h>
#include <iostream>
#include <cstring>

using std::endl;
using std::cout;

int aclrtLaunchMega(OpHandle oh[], size_t opLen,
                    uint32_t blockDim, uint32_t aicpuBlockDim,
                    aclrtStream aicpuStream, TileCallback cb, void *cbCtx){
    int ret;
    struct Args{
        const char kernelName[32] = {"testFunc"};
        const char soName[32] = {"test_lib.so"};
    }args;

    rtAicpuArgsEx_t rtArgs;
    memset(&rtArgs, 0, sizeof(rtArgs));
    rtArgs.args = &args;
    rtArgs.argsSize = sizeof(args);
    rtArgs.kernelNameAddrOffset = offsetof(struct Args, kernelName);
    rtArgs.soNameAddrOffset = offsetof(struct Args, soName);

    ret = rtAicpuKernelLaunchExWithArgs(rtKernelType_t::KERNEL_TYPE_AICPU_KFC, "PK_AICPU", 5, &rtArgs, NULL, (rtStream_t)aicpuStream, 0);

    cout<<"aicpu launch "<<ret<<endl;
    return ret;
}
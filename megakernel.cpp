#include "megakernel.h"
#include "utils.h"
#include <experiment/runtime/runtime/kernel.h>
#include <stdio.h>
#include <string.h>
#include <pthread.h>

extern char _binary_kernel_o_start[];
extern char _binary_kernel_o_end[];

pthread_once_t g_init_ctrl = PTHREAD_ONCE_INIT;
void mega_init_routine(){
    printf("init routine\n");
}

int aclrtLaunchMega(OpHandle oh[], size_t opLen,
                    uint32_t blockDim, uint32_t aicpuBlockDim,
                    aclrtStream aicpuStream, TileCallback cb, void *cbCtx){
    int ret;
    //launch aicore
    printf("kenrel size %llx\n", (_binary_kernel_o_end - _binary_kernel_o_start));
    pthread_once(&g_init_ctrl, mega_init_routine);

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
    if(ret){
        printf("aicpu launch error\n");
        return ret;
    }

    return 0;
}
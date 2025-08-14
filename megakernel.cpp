#include "megakernel.h"
#include "utils.h"
#include <experiment/runtime/runtime/kernel.h>
#include <stdio.h>
#include <string.h>
#include <pthread.h>
#include <mutex>

typedef void * DevPtr;

#define CHECK_ACL(x)                                                                        \
    do {                                                                                    \
        aclError __ret = x;                                                                 \
        if (__ret != ACL_ERROR_NONE) {                                                      \
          fprintf(stderr,"%s:%d aclError: %d\n", __FILE__, __LINE__, __ret); \
        }                                                                                   \
    } while (0);


extern char _binary_kernel_o_start[];
extern char _binary_kernel_o_end[];

std::mutex g_mutex;

pthread_once_t g_init_ctrl = PTHREAD_ONCE_INIT;
void *g_hdl = NULL;
DevPtr aicCtx = NULL;
aclrtStream g_aicStreamArr[16];

int mega_register_kernel(void **hdl){
    int ret;
    printf("%s start\n", __func__);
    void *bin = _binary_kernel_o_start;
    size_t binSize = _binary_kernel_o_end - _binary_kernel_o_start;
    rtDevBinary_t binary{.magic = RT_DEV_BINARY_MAGIC_ELF, .version = 0, .data = bin, .length = binSize};
    ret = rtRegisterAllKernel(&binary, hdl);
    if(ret){
        printf("mega register kernel failed %d\n", ret);
        return ret;
    }
    printf("mega register kernel success\n");
    return 0;
}

void mega_init_routine(){
    printf("mega init routine...\n");
    mega_register_kernel(&g_hdl);

    uint32_t devCnt = 0;
    aclrtGetDeviceCount(&devCnt);
    if(devCnt > sizeof(g_aicStreamArr)/sizeof(g_aicStreamArr[0])){
        printf("mega init wrong! too many device\n");
    }
    memset(g_aicStreamArr, 0, sizeof(g_aicStreamArr));

    CHECK_ACL(aclrtMalloc(&aicCtx, sizeof(struct AicCtx), ACL_MEM_MALLOC_HUGE_FIRST));
}

int mega_launch_aicpu(uint32_t aicpuBlockDim, aclrtStream aicpuStream){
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
    ret = rtAicpuKernelLaunchExWithArgs(rtKernelType_t::KERNEL_TYPE_AICPU_KFC, "PK_AICPU", aicpuBlockDim, &rtArgs, NULL, (rtStream_t)aicpuStream, 0);
    if(ret){
        printf("%s aicpu launch error\n", __func__);
        return ret;
    }
    return 0;
}

int mega_launch_aicore(int32_t devId, uint32_t blockDim, int64_t ctxData){
    int ret;
    aclrtStream &stm = g_aicStreamArr[devId];
    if(stm == NULL && (ret = aclrtCreateStream(&stm)) != 0){
        printf("%s create stream error\n", __func__);
        return ret;
    }

    rtArgsEx_t rtArgs;
    memset(&rtArgs, 0, sizeof(rtArgs));
    rtArgs.args = &ctxData;
    rtArgs.argsSize = sizeof(ctxData);

    if((ret = rtKernelLaunchWithHandleV2(g_hdl, 0, blockDim, &rtArgs, NULL, (rtStream_t)stm, NULL))){
        printf("%s launch error\n", __func__);
        return ret;
    }
    //test only
    CHECK_ACL(aclrtSynchronizeStream(stm));
    return 0;
}

int mega_init_ctx(DevPtr aicCtx){
    return 0;
}

int aclrtLaunchMega(OpHandle oh[], size_t opLen,
                    uint32_t blockDim, uint32_t aicpuBlockDim,
                    aclrtStream aicpuStream, TileCallback cb, void *cbCtx){
    int ret;
    std::lock_guard<std::mutex> lk(g_mutex);

    pthread_once(&g_init_ctrl, mega_init_routine);

    int32_t devId;
    if((ret = aclrtGetDevice(&devId))){
        printf("mega get devID wrong\n");
        return ret;
    }
    //init ctx
    if((ret = mega_init_ctx(aicCtx))){
        printf("mega init ctx wrong\n");
        return ret;
    }

    //launch aicore
    if((ret = mega_launch_aicore(devId, blockDim, (int64_t)aicCtx))){
        printf("mega launch aicore error\n");
        return ret;
    }

    //launch aicpu
    if((ret = mega_launch_aicpu(aicpuBlockDim, aicpuStream))){
        printf("mega launch aicore error\n");
        return ret;
    }
    return ret;
}
#include "megakernel.h"
#include "utils.h"
#include <experiment/runtime/runtime/kernel.h>
#include <experiment/runtime/runtime/dev.h>
#include <experiment/ascend_hal/driver/ascend_hal.h>
#include <stdio.h>
#include <string.h>
#include <pthread.h>
#include <unordered_map>
#include <iostream>
#include <unordered_set>
#include <mutex>
#include <vector>
#include <sstream>
#include <chrono>

#define CHECK_RT(x)                                                                        \
    do {                                                                                   \
        aclError __ret = x;                                                                \
        if (__ret != ACL_ERROR_NONE) {                                                     \
            std::cerr << __FILE__ << ":" << __LINE__ << " rtError:" << __ret << std::endl; \
            return x;                                                                      \
        }                                                                                  \
    } while (0);

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

typedef void * DevPtr;

extern char _binary_kernel_o_start[];
extern char _binary_kernel_o_end[];

std::mutex g_mutex;

char g_aicCopyBuf[MEGA_MAX_AIC_CTX_SIZE];

struct DevEnv{
    aclrtStream aicStream = NULL;
    std::unordered_set<std::string> cbMap;

    aclrtEvent ev;

    void *aicHdl = NULL;
    DevPtr aicCtx = NULL;
    DevPtr aicLocal = NULL;

    int64_t aicDim, aivDim;
    uint32_t devId;

    bool inited = false;
    DevEnv(){
    }
}g_devEnv[16];

int mega_register_kernel(void **hdl){
    int ret;
//    printf("%s start\n", __func__);
    void *bin = _binary_kernel_o_start;
    size_t binSize = _binary_kernel_o_end - _binary_kernel_o_start;
    rtDevBinary_t binary{.magic = RT_DEV_BINARY_MAGIC_ELF, .version = 0, .data = bin, .length = binSize};
    ret = rtRegisterAllKernel(&binary, hdl);
    if(ret){
        printf("mega register kernel failed %d\n", ret);
        return ret;
    }
//    printf("mega register kernel success\n");
    return 0;
}

/*
void mega_init_routine(){
    printf("mega init routine...\n");
    mega_register_kernel(&g_hdl);

    uint32_t devCnt = 0;
    aclrtGetDeviceCount(&devCnt);
    if(devCnt > sizeof(g_devEnv)/sizeof(g_devEnv[0])){
        printf("mega init wrong! too many device\n");
    }
}*/
int mega_init_device(uint32_t devId){
    p_assert(devId < sizeof(g_devEnv)/sizeof(g_devEnv[0]));
    auto &env = g_devEnv[devId];
    if(env.inited)return 0;
    mega_register_kernel(&env.aicHdl);

    env.devId = devId;
    p_assert(0 == aclrtCreateStream(&env.aicStream));
    p_assert(0 == aclrtMalloc(&env.aicCtx, MEGA_MAX_AIC_CTX_SIZE, ACL_MEM_MALLOC_HUGE_FIRST));
    p_assert(0 == rtGetDeviceInfo(devId, RT_MODULE_TYPE_AICORE, INFO_TYPE_CORE_NUM, &env.aicDim));
    p_assert(0 == rtGetDeviceInfo(devId, RT_MODULE_TYPE_VECTOR_CORE, INFO_TYPE_CORE_NUM, &env.aivDim));
//    printf("Device %d aic %d aiv %d\n", devId, env.aicDim, env.aivDim);
    p_assert(0 == aclrtMalloc(&env.aicLocal, (env.aicDim + env.aivDim) * sizeof(AicLocal), ACL_MEM_MALLOC_HUGE_FIRST));

    p_assert(0 == aclrtCreateEventExWithFlag(&env.ev, ACL_EVENT_SYNC));
    env.inited = true;
    return 0;
}

int mega_launch_aicpu(const DevEnv&env,uint32_t aicpuBlockDim, aclrtStream aicpuStream, void *cbData){
    int ret;

    p_assert(0 == aclrtStreamWaitEvent(aicpuStream, env.ev));
    //ret = aclrtResetEvent(env.ev, aicpuStream);
    //p_err_assert(0 == ret, "ret %d", ret);
    AicpuCtxArgs args;
    strcpy(args.kernelName, "testFunc");
    strcpy(args.soName, "test_lib.so");
    args.cbData = cbData;
    args.ctx = (AicCtx *)env.aicCtx;
    args.aicpuDim = aicpuBlockDim;
    rtAicpuArgsEx_t rtArgs;
    memset(&rtArgs, 0, sizeof(rtArgs));
    rtArgs.args = &args;
    rtArgs.argsSize = sizeof(args);
    rtArgs.kernelNameAddrOffset = offsetof(struct AicpuCtxArgs, kernelName);
    rtArgs.soNameAddrOffset = offsetof(struct AicpuCtxArgs, soName);
    ret = rtAicpuKernelLaunchExWithArgs(rtKernelType_t::KERNEL_TYPE_AICPU_KFC, "PK_AICPU", aicpuBlockDim, &rtArgs, NULL, (rtStream_t)aicpuStream, 0);
    if(ret){
        printf("%s aicpu launch error\n", __func__);
        return ret;
    }
    return 0;
}

int mega_launch_aicore(const DevEnv &env, uint32_t blockDim){
    int ret;

    rtArgsEx_t rtArgs;
    memset(&rtArgs, 0, sizeof(rtArgs));
    rtArgs.args = (void *)&env.aicCtx;
    rtArgs.argsSize = sizeof(void *);

    if((ret = rtKernelLaunchWithHandleV2(env.aicHdl, 0, blockDim, &rtArgs, NULL, (rtStream_t)env.aicStream, NULL))){
        printf("%s launch error\n", __func__);
        return ret;
    }
    return 0;
}

bool get_addr_offset(const OpHandle &handle, int64_t &addrOffset)
{
    std::string command = "nm -C " + std::string(handle.obj_name) + " | grep " + std::string(handle.kernel_name);
    FILE *pipe = popen(command.c_str(), "r");
    if (!pipe) {
        printf("Failed to execute command: %s\n", command.c_str());
        return false;
    }

    char buffer[128];
    std::string result;
    while (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
        result += buffer;
    }
    pclose(pipe);
    if (result.empty()) {
        std::cerr << "No output received from nm command." << std::endl;
        return false;
    }

    std::istringstream stream(result);
    std::string line;
    uint64_t baseAddr = 0;
    uint64_t implAddr = 0;
    auto postfix = "_impl.cube";
    if (handle.type == 1) {
        postfix = "_impl.vector";
    }
    std::string implFuncName = std::string(handle.kernel_name) + postfix;
    while (std::getline(stream, line)) {
        std::istringstream iss(line);
        std::string addrStr, flagStr, symbolStr;
        if (!(iss >> addrStr)) continue;
        if (!(iss >> flagStr)) continue;
        if (iss >> symbolStr) {
            if (symbolStr == handle.kernel_name) {
                baseAddr = std::stoul(addrStr, nullptr, 16);
            } else if (symbolStr == implFuncName) {
                implAddr = std::stoul(addrStr, nullptr, 16);
            }
        }
    }

    if (baseAddr == 0 && implAddr == 0) {
        std::cerr << "Failed to find addresses for kernel: " << handle.kernel_name << std::endl;
        return false;
    }

    addrOffset = implAddr - baseAddr;
//    std::cout << result << std::endl;
//    std::cout << "offset: " << addrOffset << std::endl;
    return true;
}

int register_and_get_base_addr(const OpHandle &handle, void *&baseAddr)
{
    void *buf = NULL;
    long size = 0;
    FILE *fp = fopen(handle.obj_name, "r");
    fseek(fp, 0, SEEK_END);
    buf = malloc(size = ftell(fp));
    fseek(fp, 0, SEEK_SET);
    fread(buf, size, 1, fp);
    fclose(fp);

    // 函数注册
    uint32_t magic = RT_DEV_BINARY_MAGIC_ELF;
    if (handle.type == 1) {
        magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    }
    rtDevBinary_t binary{
        .magic = magic,
        .version = 0,
        .data = buf,
        .length = (uint64_t)size,
    };
    void *binHdl = NULL;
    CHECK_RT(rtDevBinaryRegister(&binary, &binHdl));
    CHECK_RT(rtFunctionRegister(binHdl, handle.kernel_name, handle.kernel_name, handle.kernel_name, 0));

    // 获取函数地址
    void *stubFunc;
    CHECK_RT(rtGetFunctionByName(handle.kernel_name, &stubFunc))
    if(rtGetAddrByFun((void *)((char *)stubFunc), &baseAddr)){
        printf("cannot get addr by fun for %s\n", handle.kernel_name);
        abort();
    }
//    printf("kernel %s stub %lx addr %lx \n", handle.kernel_name, stubFunc, (unsigned long)baseAddr);
    return 0;
}

int get_op_addr(const OpHandle &handle, void *&addr)
{
    p_assert(register_and_get_base_addr(handle, addr) == 0);
    int64_t addrOffset = 0;
    p_assert(get_addr_offset(handle, addrOffset) == true);
    addr = (void *)((uintptr_t)addr + addrOffset);
    return 0;
}

int mega_init_ctx(DevEnv &env, OpHandle oh[], size_t opLen, uint32_t blockDim, const std::string &cb, aclrtStream aicpuStream){
    int ret;
    AicCtx *ctx = (AicCtx *)g_aicCopyBuf;
    memset(ctx, 0, offsetof(AicCtx, opCtx));
    ctx->opLen = opLen;
    ctx->local = (AicLocal *)env.aicLocal;
    ctx->cbHash = std::hash<std::string>()(cb);
    ctx->blockDim = blockDim;
    ctx->aicCnt = env.aicDim;
    ctx->aivCnt = env.aivDim;
    ctx->devId = env.devId;
    char *args_start = (char *)&ctx->opCtx[opLen];
    args_start = (char *)ALIGN_UP((unsigned long long)args_start, 8);

    for(size_t i = 0;i<opLen;i++){
        const OpHandle &x = oh[i];
        OpCtx &y = ctx->opCtx[i];

        p_assert(get_op_addr(x, y.addr) == 0);
        y.args_offset = args_start - g_aicCopyBuf;
        y.type = x.type == 0 ? OP_TYPE_CUBE : OP_TYPE_VEC;

        p_assert(y.args_offset + x.args_size <= MEGA_MAX_AIC_CTX_SIZE);
        memcpy(args_start, x.args, x.args_size);
        args_start += x.args_size;
        args_start = (char *)ALIGN_UP((unsigned long long)args_start, 8);
    }

    size_t clearSize =  (env.aicDim + env.aivDim) * sizeof(AicLocal);
    p_assert(0 == aclrtMemsetAsync(env.aicLocal,clearSize, 0, clearSize, env.aicStream));
    p_assert(0 == aclrtMemcpyAsync(env.aicCtx, MEGA_MAX_AIC_CTX_SIZE, ctx, args_start - (char *)ctx,
                                   ACL_MEMCPY_HOST_TO_DEVICE, env.aicStream));
    p_assert(0 == aclrtRecordEvent(env.ev, env.aicStream));

    if(env.cbMap.find(cb) == env.cbMap.end()){
        // 第一次调用
        FILE *fp = fopen(cb.c_str(), "r");
        p_assert(fp);
        fseek(fp, 0, SEEK_END);
        size_t size;
        size = ftell(fp);
        CbLoadArgs *args = (CbLoadArgs *)malloc(sizeof(CbLoadArgs) + size);
        args->bufSize = size;
        fseek(fp, 0, SEEK_SET);
        fread(args->soBuf, size, 1, fp);
        fclose(fp);

        strcpy(args->kernelName, "loadCb");
        strcpy(args->soName, "test_lib.so");
        args->hash = std::hash<std::string>()(cb);
        rtAicpuArgsEx_t rtArgs;
        memset(&rtArgs, 0, sizeof(rtArgs));
        rtArgs.args = args;
        rtArgs.argsSize = sizeof(CbLoadArgs) + size;
        rtArgs.kernelNameAddrOffset = offsetof(struct CbLoadArgs, kernelName);
        rtArgs.soNameAddrOffset = offsetof(struct CbLoadArgs, soName);
        ret = rtAicpuKernelLaunchExWithArgs(rtKernelType_t::KERNEL_TYPE_AICPU_KFC, "LOADCB_AICPU", 1, &rtArgs, NULL, (rtStream_t)aicpuStream, 0);
        free(args);
        env.cbMap.insert(cb);
    }

    return 0;
}

int aclrtLaunchMega(OpHandle oh[], size_t opLen,
                    uint32_t blockDim, uint32_t aicpuBlockDim,
                    aclrtStream aicpuStream, const std::string &cb, void *cbData){
    int ret;
    std::lock_guard<std::mutex> lk(g_mutex);

    int32_t devId;
    auto start = std::chrono::steady_clock::now();
    if((ret = aclrtGetDevice(&devId))){
        printf("mega get devID wrong\n");
        return ret;
    }
    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<double, std::milli> elapsed = end - start;
    printf("Get Device spent %lf ms\n", elapsed.count());

    //init device
    start = std::chrono::steady_clock::now();
    if((ret = mega_init_device(devId))){
        printf("mega init device wrong\n");
        return ret;
    }
    DevEnv &env = g_devEnv[devId];
    end = std::chrono::steady_clock::now();
    elapsed = end - start;
    printf("Init Device spent %lf ms\n", elapsed.count());

    //init ctx
    start = std::chrono::steady_clock::now();
    if((ret = mega_init_ctx(env, oh, opLen, blockDim, cb, aicpuStream))){
        printf("mega init ctx wrong\n");
        return ret;
    }
    end = std::chrono::steady_clock::now();
    elapsed = end - start;
    printf("Init Context spent %lf ms\n", elapsed.count());

    //launch aicore
    if((ret = mega_launch_aicore(env, blockDim))){
        printf("mega launch aicore error\n");
        return ret;
    }

    //launch aicpu
    if((ret = mega_launch_aicpu(env, aicpuBlockDim, aicpuStream, cbData))){
        printf("mega launch aicore error\n");
        return ret;
    }


#if 0
    {
        ret = aclrtSynchronizeStream(g_devEnv[devId].aicStream);
        AicLocal tmp[60];
        aclrtMemcpy(&tmp, sizeof(tmp), g_devEnv[devId].aicLocal, sizeof(tmp), ACL_MEMCPY_DEVICE_TO_HOST);
        for(auto &x : tmp){
            printf("%d %x  last %llu\n",x.globalBlockID,  x.dfxSts, x._lastInfo);
        }
        p_err_assert(ret == 0, "%d", ret);
    }
#endif
    return ret;
}
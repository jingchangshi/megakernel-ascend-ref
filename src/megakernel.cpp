#include "megakernel.h"
#include "utils.h"
#include <experiment/runtime/runtime/kernel.h>
#include <experiment/runtime/runtime/dev.h>
#include <experiment/ascend_hal/driver/ascend_hal.h>
#include <experiment/runtime/runtime/rt_ffts.h>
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
#include "log.h"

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
    struct OpInfo{
        void* addr;
        int64_t mix_aiv_offset;
    };
    std::unordered_map<std::string, OpInfo> opMap;

    aclrtEvent ev;

    void *aicHdl = NULL;
    DevPtr aicCtx = NULL;
    DevPtr aicLocal = NULL;
    DevPtr cbData = NULL;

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
    p_assert(0 == aclrtMalloc(&env.cbData, MEGA_MAX_CB_CTX_SIZE, ACL_MEM_MALLOC_HUGE_FIRST));

    p_assert(0 == aclrtCreateEventExWithFlag(&env.ev, ACL_EVENT_SYNC));
    env.inited = true;
    return 0;
}

int mega_launch_aicpu(
    const DevEnv &env, uint32_t aicpuBlockDim, aclrtStream aicpuStream, void *cbData, uint32_t flags) {
    int ret = 0;

    p_assert(0 == aclrtStreamWaitEvent(aicpuStream, env.ev));
    //ret = aclrtResetEvent(env.ev, aicpuStream);
    //p_err_assert(0 == ret, "ret %d", ret);
    AicpuCtxArgs args;
    strcpy(args.kernelName, "testFunc");
    strcpy(args.soName, "libaicpu_manager.so");
    args.cbData = env.cbData;
    args.ctx = (AicCtx *)env.aicCtx;
    args.aicpuDim = aicpuBlockDim;
    args.flags = flags;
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

bool parse_nm_result(const std::string &nmStr, const std::string &baseName, const std::string &targetName,
                     int64_t &offset)
{
    std::istringstream stream(nmStr);
    std::string line;
    uint64_t baseAddr = 0;
    uint64_t targetAddr = 0;
    uint16_t findFlag = 0;
    while (std::getline(stream, line)) {
        std::istringstream iss(line);
        std::string addrStr, flagStr, symbolStr;
        if (!(iss >> addrStr))
            continue;
        if (!(iss >> flagStr))
            continue;
        if (iss >> symbolStr) {
            if (symbolStr == baseName) {
                baseAddr = std::stoul(addrStr, nullptr, 16);
                findFlag++;
            } else if (symbolStr == targetName) {
                targetAddr = std::stoul(addrStr, nullptr, 16);
                findFlag++;
            }
        }
    }

    if (findFlag != 2) { // 2 means both base and targe addresses are found
        std::cerr << "Failed to find addresses for : " << baseName << " and " << targetName << std::endl;
        return false;
    }

    offset = targetAddr - baseAddr;
//    std::cout << targetName << " offset " << offset << std::endl;
    return true;
}

bool get_addr_offset(const OpHandle &handle, int64_t &addrOffset, int64_t &mixAivOffset)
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
//    std::cout << result << std::endl;

    auto ret = true;
    auto name = std::string(handle.kernel_name);
    if (handle.type == 0 || handle.type == 1) { // 0:aic 1:aiv
        ret = parse_nm_result(result, name, name + "_impl", addrOffset);
        mixAivOffset = 0;
    } else if (handle.type == 2) {  // 2:mix
        ret = parse_nm_result(result, name + "_mix_aic", name + "_impl_mix_aic", addrOffset);
        ret = ret && parse_nm_result(result, name + "_impl_mix_aic", name + "_impl_mix_aiv", mixAivOffset);
    } else {
        ret = false;
    }
    return ret;
}

int register_and_get_base_addr(const OpHandle &handle, void *&baseAddr)
{
    void *buf = NULL;
    long size = 0;
    std::cout << "open op: " << handle.obj_name << std::endl;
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
    auto ret = rtFunctionRegister(binHdl, handle.kernel_name, handle.kernel_name, handle.kernel_name, 0);
    if (ret != ACL_ERROR_NONE) {
        if (ret != ACL_ERROR_RT_KERNEL_DUPLICATE) {
            printf("[ERROR] Register kernel %s failed with ret %ld.\n", handle.kernel_name, ret);
            return ret;
        }
        printf("[WARN] kernel %s has registered before.\n", handle.kernel_name);
    }

    // 获取函数地址
    void *stubFunc;
    CHECK_RT(rtGetFunctionByName(handle.kernel_name, &stubFunc))
    if (rtGetAddrByFun((void *)((char *)stubFunc), &baseAddr)) {
        printf("cannot get addr by fun for %s\n", handle.kernel_name);
        abort();
    }
//    printf("kernel %s stub %lx addr %lx \n", handle.kernel_name, stubFunc, (unsigned long)baseAddr);
    return 0;
}

int get_op_addr(const OpHandle &handle, void *&addr, int64_t &mixAivoffset)
{
    p_assert(register_and_get_base_addr(handle, addr) == 0);
    int64_t addrOffset = 0;
    p_assert(get_addr_offset(handle, addrOffset, mixAivoffset) == true);
    addr = (void *)((uintptr_t)addr + addrOffset);
    return 0;
}

int mega_init_ctx(DevEnv &env, OpHandle oh[], size_t opLen, uint32_t blockDim, const std::string &cb, void* cbData,
                  size_t cbDataSize, aclrtStream aicpuStream)
{
    int ret;
    // cbData copy
    if (cbData != nullptr) {
        p_assert(0 == aclrtMemcpyAsync(env.cbData, MEGA_MAX_CB_CTX_SIZE, cbData, cbDataSize, 
        ACL_MEMCPY_HOST_TO_DEVICE, env.aicStream));
    }

    AicCtx *ctx = (AicCtx *)g_aicCopyBuf;
    memset(ctx, 0, offsetof(AicCtx, opCtx));
    ctx->opLen = opLen;
    ctx->local = (AicLocal *)env.aicLocal;
    ctx->cbHash = std::hash<std::string>()(cb);
    ctx->blockDim = blockDim;
    ctx->aicCnt = env.aicDim;
    ctx->aivCnt = env.aivDim;
    ctx->devId = env.devId;
    
    uint64_t fftsAddr{0};
    uint32_t fftsLen{0};
    rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
    ctx->fftsAddr = fftsAddr;

    char *args_start = (char *)&ctx->opCtx[opLen];
    args_start = (char *)ALIGN_UP((unsigned long long)args_start, 8);
//    TRACE_BEGIN(mega_init_ctx_args);
//    TRACE_RECORD_BEGIN(mega_init_ctx_args_op);
//    TRACE_RECORD_BEGIN(mega_init_ctx_args_copy);
    for (size_t i = 0; i < opLen; i++) {
        const OpHandle &x = oh[i];
        OpCtx &y = ctx->opCtx[i];
//        uint64_t tS= GetTimeNs();
        // p_assert(get_op_addr(x, y.addr, y.mix_aiv_offset) == 0);
        auto it = env.opMap.find(x.kernel_name);
        if(it != env.opMap.end()){
            y.addr = env.opMap[x.kernel_name].addr;
            y.mix_aiv_offset = env.opMap[x.kernel_name].mix_aiv_offset;
        }
        else {
            p_assert(get_op_addr(x, y.addr, y.mix_aiv_offset) == 0);
            env.opMap.insert({x.kernel_name, {y.addr, y.mix_aiv_offset}});
        }
        y.args_offset = args_start - g_aicCopyBuf;
        y.type = OP_TYPE_CUBE + x.type;
//        uint64_t tE= GetTimeNs() - tS;
//        TRACE_RECORD_TICK(mega_init_ctx_args_op, tE);
//
//        uint64_t tS_2= GetTimeNs();
        p_assert(y.args_offset + x.args_size <= MEGA_MAX_AIC_CTX_SIZE);
        memcpy(args_start, x.args, x.args_size);
        args_start += x.args_size;
        args_start = (char *)ALIGN_UP((unsigned long long)args_start, 8);
//        uint64_t tE_2= GetTimeNs() - tS_2;
//        TRACE_RECORD_TICK(mega_init_ctx_args_copy, tE_2);
    }
//    TRACE_END(mega_init_ctx_args);
//    TRACE_RECORD_PRINT(mega_init_ctx_args_op);
//    TRACE_RECORD_PRINT(mega_init_ctx_args_copy);
//    TRACE_BEGIN(aclrtRecordEvent);
    size_t clearSize = (env.aicDim + env.aivDim) * sizeof(AicLocal);
    p_assert(0 == aclrtMemsetAsync(env.aicLocal, clearSize, 0, clearSize, env.aicStream));
    p_assert(0 == aclrtMemcpyAsync(env.aicCtx, MEGA_MAX_AIC_CTX_SIZE, ctx, args_start - (char *)ctx,
                                   ACL_MEMCPY_HOST_TO_DEVICE, env.aicStream));
    p_assert(0 == aclrtRecordEvent(env.ev, env.aicStream));
//    TRACE_END(aclrtRecordEvent);
//
//    TRACE_BEGIN(cbMap);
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
        strcpy(args->soName, "libaicpu_manager.so");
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
//    TRACE_END(cbMap);

//    TRACE_PRINT(mega_init_ctx_args);
//    TRACE_PRINT(aclrtRecordEvent);
//    TRACE_PRINT(cbMap);
//    std::cout << "mega_init_ctx args size " << args_start - (char *)ctx << std::endl;
    return 0;
}

int aclrtLaunchMega(OpHandle oh[], size_t opLen,
                    uint32_t blockDim, uint32_t aicpuBlockDim,
                    aclrtStream aicpuStream, const std::string &cb, void *cbData, 
                    size_t cbDataSize, uint32_t flags, uint64_t &timeS){
    TRACE_BEGIN(aclrtLaunchMega_);
    int ret;
    TRACE_BEGIN(aclrtLaunchMega_lk);
    std::lock_guard<std::mutex> lk(g_mutex);
    TRACE_END(aclrtLaunchMega_lk);
    int32_t devId;
    TRACE_BEGIN(aclrtGetDevice);
    if((ret = aclrtGetDevice(&devId))){
        printf("mega get devID wrong\n");
        return ret;
    }
    TRACE_END(aclrtGetDevice);

    //init device
    TRACE_BEGIN(mega_init_device);
    if((ret = mega_init_device(devId))){
        printf("mega init device wrong\n");
        return ret;
    }
    TRACE_END(mega_init_device);
    DevEnv &env = g_devEnv[devId];

    //init ctx
    TRACE_BEGIN(mega_init_ctx);
    if((ret = mega_init_ctx(env, oh, opLen, blockDim, cb, cbData, cbDataSize, aicpuStream))){
        printf("mega init ctx wrong\n");
        return ret;
    }
    TRACE_END(mega_init_ctx);
    TRACE_PRINT(mega_init_ctx);
    TRACE_END(aclrtLaunchMega_);
    TRACE_PRINT(aclrtLaunchMega_);
    timeS = GetTimeNs();
    TRACE_BEGIN(mega_launch_aicore);
    //launch aicore
    if((ret = mega_launch_aicore(env, blockDim))){
        printf("mega launch aicore error\n");
        return ret;
    }
    TRACE_END(mega_launch_aicore);

    //launch aicpu
    TRACE_BEGIN(mega_launch_aicpu);
    if((ret = mega_launch_aicpu(env, aicpuBlockDim, aicpuStream, cbData, flags))){
        printf("mega launch aicore error\n");
        return ret;
    }
    TRACE_END(mega_launch_aicpu);
//    TRACE_PRINT(aclrtLaunchMega_lk);
//    TRACE_PRINT(aclrtGetDevice);
//    TRACE_PRINT(mega_init_device);
//    TRACE_PRINT(mega_init_ctx);
//    TRACE_PRINT(mega_launch_aicore);
//    TRACE_PRINT(mega_launch_aicpu);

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


int aclrtLaunchMega(OpHandle oh[], size_t opLen,
                    uint32_t blockDim, uint32_t aicpuBlockDim,
                    aclrtStream aicpuStream, const std::string &cb, void *cbData,
                    size_t cbDataSize, uint32_t flags){

    TRACE_BEGIN(aclrtLaunchMega_);
    int ret;
    TRACE_BEGIN(aclrtLaunchMega_lk);
    std::lock_guard<std::mutex> lk(g_mutex);
    TRACE_END(aclrtLaunchMega_lk);
    int32_t devId;
    TRACE_BEGIN(aclrtGetDevice);
    if((ret = aclrtGetDevice(&devId))){
        printf("mega get devID wrong\n");
        return ret;
    }
    TRACE_END(aclrtGetDevice);

    //init device
    TRACE_BEGIN(mega_init_device);
    if((ret = mega_init_device(devId))){
        printf("mega init device wrong\n");
        return ret;
    }
    TRACE_END(mega_init_device);
    DevEnv &env = g_devEnv[devId];

    //init ctx
    TRACE_BEGIN(mega_init_ctx);
    if((ret = mega_init_ctx(env, oh, opLen, blockDim, cb, cbData, cbDataSize, aicpuStream))){
        printf("mega init ctx wrong\n");
        return ret;
    }
    TRACE_END(mega_init_ctx);
    TRACE_END(aclrtLaunchMega_);
    TRACE_BEGIN(mega_launch_aicore);
    //launch aicore
    if((ret = mega_launch_aicore(env, blockDim))){
        printf("mega launch aicore error\n");
        return ret;
    }
    TRACE_END(mega_launch_aicore);

    //launch aicpu
    TRACE_BEGIN(mega_launch_aicpu);
    if((ret = mega_launch_aicpu(env, aicpuBlockDim, aicpuStream, cbData, flags))){
        printf("mega launch aicore error\n");
        return ret;
    }
    TRACE_END(mega_launch_aicpu);

    TRACE_PRINT(aclrtLaunchMega_);
//    TRACE_PRINT(aclrtLaunchMega_lk);
//    TRACE_PRINT(aclrtGetDevice);
//    TRACE_PRINT(mega_init_device);
//    TRACE_PRINT(mega_init_ctx);
//    TRACE_PRINT(mega_launch_aicore);
//    TRACE_PRINT(mega_launch_aicpu);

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


/**
 * launch aicpu agent
 * 下发一个aicpu算子: notfiy/wait
 * data 是传输的数据
 */
int aclrtLaunchMegaTask(aclrtStream aicpuStream, void *data) {
    int32_t devId = 0;
    int ret = 0;
    if ((ret = aclrtGetDevice(&devId))) {
        printf("mega get devID wrong\n");
        return ret;
    }
 
    DevEnv &env = g_devEnv[devId];
 
    // p_assert(0 == aclrtStreamWaitEvent(aicpuStream, env.ev));
    // ret = aclrtResetEvent(env.ev, aicpuStream);
    // p_err_assert(0 == ret, "ret %d", ret);
    AicpuCtxArgs args;
    strcpy(args.kernelName, "aicpu_mq_agent");
    strcpy(args.soName, "libaicpu_manager.so");
    args.cbData = data;
    args.ctx = (AicCtx *)env.aicCtx;
    uint32_t aicpuBlockDim = 1; // 每个req stream只启动一个apicpu_agent
    args.aicpuDim = aicpuBlockDim;
    rtAicpuArgsEx_t rtArgs;
    memset(&rtArgs, 0, sizeof(rtArgs));
    rtArgs.args = &args;
    rtArgs.argsSize = sizeof(args);
    rtArgs.kernelNameAddrOffset = offsetof(struct AicpuCtxArgs, kernelName);
    rtArgs.soNameAddrOffset = offsetof(struct AicpuCtxArgs, soName);
    printf("start aicpu_mq_agent !\n");
    ret = rtAicpuKernelLaunchExWithArgs(
        rtKernelType_t::KERNEL_TYPE_AICPU_KFC, "PK_AICPU", aicpuBlockDim, &rtArgs, NULL, (rtStream_t)aicpuStream, 0);
    if (ret) {
        printf("%s aicpu launch error\n", __func__);
        return ret;
    }
    printf("start aicpu_mq_agent done !\n");
    return 0;
}


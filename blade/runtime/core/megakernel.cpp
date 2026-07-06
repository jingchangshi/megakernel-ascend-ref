#include "megakernel.h"
#include "utils.h"
#include <cinttypes>
#include <runtime/runtime/kernel.h>
#include <runtime/runtime/dev.h>
#include <driver/ascend_hal.h>
#include <runtime/runtime/rt_ffts.h>
#include <securec.h>
#include <stdio.h>
#include <string.h>
#include <pthread.h>
#include <unordered_map>
#include <iostream>
#include <unordered_set>
#include <mutex>
#include <vector>
#include <algorithm>
#include <sstream>
#include <chrono>
#include <dlfcn.h>
#include "tracer.h"
#include "utils.h"


uint64_t rdtsc_resolution_hz = 0;

extern "C" {__attribute__((weak)) void *__dso_handle = nullptr;}

typedef void * DevPtr;

extern char _binary_kernel_o_start[];
extern char _binary_kernel_o_end[];

std::mutex g_mutex;

void *g_aicCopyBuf = nullptr;

#define DEVICE_NUM 16
struct tagRegBaseAddr {
    bool flag;
    uint64_t regBaseAddr;
    tagRegBaseAddr():flag(false), regBaseAddr(0) {}

};
tagRegBaseAddr regBaseAddrArray[DEVICE_NUM];

struct DevEnv{
    aclrtStream aicStream = NULL;
    std::unordered_set<std::string> cbMap;
    struct OpInfo{
        void* addr;
        int64_t mix_aiv_offset;
    };
    std::unordered_map<std::string, OpInfo> opMap;

    aclrtEvent ev;
    aclrtEvent evPrevLaunch;  // recorded at the end of each aclrtLaunchMega; next refreshCtx waits on this (non-blocking) instead of aclrtSynchronizeStream

    void *aicHdl = NULL;
    DevPtr aicCtx = NULL;
    DevPtr aicLocal = NULL;
    DevPtr cbData = NULL;
    uint64_t cbDependScoreBoardOffset = 0;
    uint64_t cbDependScoreBoardSize = 0;

    bool ctxCopied = false;
    bool cbDataCopied = false;
    bool scoreboardPreCleared = false; // true when scoreboard has been async-zeroed at end of previous launch
    uint32_t ioTableOffset = 0;
#ifdef ENABLE_PROFILE
    DevPtr aicProfSts = NULL;
#endif

    int64_t aicDim, aivDim;
    uint32_t devId;
    uint32_t cbDataCapacity;
    bool inited = false;
    DevEnv(){
    }
}g_devEnv[16];

int mega_register_kernel(void **hdl){
    int ret;
    void *bin = _binary_kernel_o_start;
    size_t binSize = _binary_kernel_o_end - _binary_kernel_o_start;
    rtDevBinary_t binary{.magic = RT_DEV_BINARY_MAGIC_ELF, .version = 0, .data = bin, .length = binSize};
    ret = rtRegisterAllKernel(&binary, hdl);
    if (ret) {
        mk_err("mega register kernel failed %d\n", ret);
        return ret;
    }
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
    mk_logger_init();
    MK_ASSERT(devId < sizeof(g_devEnv)/sizeof(g_devEnv[0]));
    auto &env = g_devEnv[devId];
    if(env.inited)return 0;
    mega_register_kernel(&env.aicHdl);

    env.devId = devId;
    MK_ASSERT(0 == aclrtCreateStream(&env.aicStream));
    MK_ASSERT(0 == aclrtMalloc(&env.aicCtx, MEGA_MAX_AIC_CTX_SIZE, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(0 == rtGetDeviceInfo(devId, RT_MODULE_TYPE_AICORE, INFO_TYPE_CORE_NUM, &env.aicDim));
    MK_ASSERT(0 == rtGetDeviceInfo(devId, RT_MODULE_TYPE_VECTOR_CORE, INFO_TYPE_CORE_NUM, &env.aivDim));
    mk_info("[mega_init_device] devId=%u aicDim=%ld aivDim=%ld vdc=%ld\n",
        devId, env.aicDim, env.aivDim, env.aivDim / env.aicDim);
    fflush(stdout);
    if (g_logfp) { fprintf(g_logfp, "[mega_init_device] devId=%u aicDim=%ld aivDim=%ld vdc=%ld\n", devId, env.aicDim, env.aivDim, env.aivDim/env.aicDim); fflush(g_logfp); }
    MK_ASSERT(0 == aclrtMalloc(&env.aicLocal, (env.aicDim + env.aivDim) * sizeof(AicLocal), ACL_MEM_MALLOC_HUGE_FIRST));
#ifdef ENABLE_PROFILE
    MK_ASSERT(0 == aclrtMalloc(&env.aicProfSts, (env.aicDim + env.aivDim) * (sizeof(Metrics)), ACL_MEM_MALLOC_HUGE_FIRST));
#endif
    MK_ASSERT(0 == aclrtMalloc(&env.cbData, MEGA_DEFAULT_CB_CTX_SIZE, ACL_MEM_MALLOC_HUGE_FIRST));
    env.cbDataCapacity = MEGA_DEFAULT_CB_CTX_SIZE;
    MK_ASSERT(0 == aclrtCreateEventExWithFlag(&env.ev, ACL_EVENT_SYNC));
    MK_ASSERT(0 == aclrtCreateEventExWithFlag(&env.evPrevLaunch, ACL_EVENT_SYNC));
    env.inited = true;
    return 0;
}

uint64_t get_register_base_addr(int32_t deviceId) {
    if (deviceId >= DEVICE_NUM) {
        mk_err("Invalid device ID %d.\n", deviceId);
        return 0;
    }

    if (regBaseAddrArray[deviceId].flag == true) {
        mk_info("register base addr 0x%" PRIx64 ".\n", regBaseAddrArray[deviceId].regBaseAddr);
        return regBaseAddrArray[deviceId].regBaseAddr;
    }

    auto halFunc = (int (*)(int type, void *paramValue, size_t paramValueSize, void *outValue,
        size_t *outSizeRet))dlsym(nullptr, "halMemCtl");
    if (halFunc == nullptr) {
        mk_err("Hal function not found.");
        return 0;
    }

    struct AddrMapInPara inMapPara;
    struct AddrMapOutPara outMapPara;
    inMapPara.devid = deviceId;
    inMapPara.addr_type = ADDR_MAP_TYPE_REG_AIC_CTRL; // ADDR_MAP_TYPE_REG_AIC_CTRL == 2
    auto ret = halFunc(0, reinterpret_cast<void *>(&inMapPara), sizeof(struct AddrMapInPara),
        reinterpret_cast<void *>(&outMapPara), nullptr);
    if (ret != 0) {
        mk_err("Map reg addr fail, maybe others are using current device. (ret=%d)\n", ret);
        return 0;
    }
    // printf("ptr = 0x%llx , len = %llu\n", outMapPara.ptr, outMapPara.len);
    regBaseAddrArray[deviceId].regBaseAddr = outMapPara.ptr;
    regBaseAddrArray[deviceId].flag = true;
    return outMapPara.ptr;
}

int mega_launch_aicpu(
    const DevEnv &env, uint32_t aicpuBlockDim, aclrtStream aicpuStream, void *cbData, uint32_t flags) {
    int ret = 0;
    MK_ASSERT(0 == aclrtStreamWaitEvent(aicpuStream, env.ev));
    AicpuCtxArgs args;
    strcpy(args.kernelName, "testFunc");
    strcpy(args.soName, "libaicpu_manager.so");
    args.cbData = env.cbData;
    args.ctx = (AicCtx *)env.aicCtx;
    args.aicpuDim = aicpuBlockDim;
    args.flags = flags;
    args.regBaseAddr = get_register_base_addr((int32_t &)env.devId);
    rtAicpuArgsEx_t rtArgs;
    memset(&rtArgs, 0, sizeof(rtArgs));
    rtArgs.args = &args;
    rtArgs.argsSize = sizeof(args);
    rtArgs.kernelNameAddrOffset = offsetof(struct AicpuCtxArgs, kernelName);
    rtArgs.soNameAddrOffset = offsetof(struct AicpuCtxArgs, soName);
    //ret = rtAicpuKernelLaunchExWithArgs(rtKernelType_t::KERNEL_TYPE_AICPU_KFC, "PK_AICPU", aicpuBlockDim, &rtArgs, NULL, (rtStream_t)aicpuStream, 0);
    ret = rtAicpuKernelLaunchExWithArgs(rtKernelType_t::KERNEL_TYPE_AICPU, "LOADCB_AICPU", aicpuBlockDim, &rtArgs, NULL, (rtStream_t)aicpuStream, 0);
    if(ret){
        mk_err("%s aicpu launch error\n", __func__);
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
        mk_err("%s launch error\n", __func__);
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
            }

            if (symbolStr == targetName) {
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
    return true;
}

bool get_addr_offset(const OpHandle &handle, int64_t &addrOffset, int64_t &mixAivOffset)
{
    std::string command = "nm -C " + std::string(handle.objectPath) + " | grep " + std::string(handle.kernelName);
    FILE *pipe = popen(command.c_str(), "r");
    if (!pipe) {
        mk_err("Failed to execute command: %s\n", command.c_str());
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

    auto ret = true;
    auto name = std::string(handle.kernelName);
    std::string impl_suffix = (handle.type & TRITON_FLAG) ? "" : "_impl";
    if (is_aiv_op_type(handle.type) || is_aic_op_type(handle.type)) { // 0:aic 1:aiv
        ret = parse_nm_result(result, name, name + impl_suffix, addrOffset);
        mixAivOffset = 0;
    } else if (is_mix_op_type(handle.type)) {  // 2:mix
        ret = parse_nm_result(result, name + "_mix_aic", name + impl_suffix + "_mix_aic", addrOffset);
        ret = ret && parse_nm_result(result, name + impl_suffix + "_mix_aic", name + impl_suffix + "_mix_aiv", mixAivOffset);
    } else {
        ret = false;
    }
    return ret;
}

int register_and_get_base_addr(const OpHandle &handle, void *&baseAddr)
{
    void *buf = NULL;
    long size = 0;
    std::cout << "open op: " << handle.objectPath << std::endl;
    FILE *fp = fopen(handle.objectPath, "r");
    if (!fp) {
        std::cerr << "MEGA Error: cannot open " << handle.objectPath << " errno=" << errno << std::endl;
        abort();
    }
    fseek(fp, 0, SEEK_END);
    size = ftell(fp);
    buf = malloc(size);
    fseek(fp, 0, SEEK_SET);
    if (fread(buf, size, 1, fp) != 1) {
        std::cerr << "MEGA Error: fread failed for " << handle.objectPath << std::endl;
        fclose(fp);
        free(buf);
        abort();
    }
    fclose(fp);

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
    aclError rtRet = rtDevBinaryRegister(&binary, &binHdl);
    if (rtRet != ACL_ERROR_NONE) {
        std::cerr << "MEGA Error: rtDevBinaryRegister failed for " << handle.kernelName
                  << " type=" << handle.type << " ret=" << rtRet << std::endl;
        free(buf);
        return rtRet;
    }
    auto ret = rtFunctionRegister(binHdl, handle.kernelName, handle.kernelName, handle.kernelName, 0);
    if (ret != ACL_ERROR_NONE) {
        if (ret != ACL_ERROR_RT_KERNEL_DUPLICATE) {
            mk_err("[ERROR] Register kernel %s failed with ret %d.\n", handle.kernelName, ret);
            free(buf);
            return ret;
        }
        mk_debug("[WARN] kernel %s has registered before.\n", handle.kernelName);
    }

    void *stubFunc;
    rtRet = rtGetFunctionByName(handle.kernelName, &stubFunc);
    if (rtRet != ACL_ERROR_NONE) {
        std::cerr << "MEGA Error: rtGetFunctionByName failed for " << handle.kernelName
                  << " ret=" << rtRet << std::endl;
        free(buf);
        return rtRet;
    }
    if (rtGetAddrByFun((void *)((char *)stubFunc), &baseAddr)) {
        std::cerr << "MEGA Error: rtGetAddrByFun failed for " << handle.kernelName << std::endl;
        free(buf);
        abort();
    }
    free(buf);
    return 0;
}

int get_op_addr(const OpHandle &handle, void *&addr, int64_t &mixAivoffset)
{
    int ret = register_and_get_base_addr(handle, addr);
    if (ret != 0) {
        std::cerr << "MEGA Error: register_and_get_base_addr failed for " << handle.kernelName << " ret=" << ret << std::endl;
        return ret;
    }
    int64_t addrOffset = 0;
    if (!get_addr_offset(handle, addrOffset, mixAivoffset)) {
        std::cerr << "MEGA Error: get_addr_offset failed for " << handle.kernelName << std::endl;
        return -1;
    }
    addr = (void *)((uintptr_t)addr + addrOffset);
    return 0;
}

int get_or_cache_op_addr(const OpHandle& x, DevEnv& env, void*& addr,
                         int64_t& mix_aiv_offset, size_t op_idx)
{
    auto it = env.opMap.find(x.kernelName);
    if (it != env.opMap.end()) {
        addr = it->second.addr;
        mix_aiv_offset = it->second.mix_aiv_offset;
        return 0;
    }

    int ret = get_op_addr(x, addr, mix_aiv_offset);
    if (ret != 0) {
        std::cerr << "MEGA Error: get_op_addr failed for op[" << op_idx
                  << "] kernel=" << x.kernelName << std::endl;
        return ret;
    }

    env.opMap.insert({x.kernelName, {addr, mix_aiv_offset}});
    return 0;
}

inline void fill_aic_ctx_meta(AicCtx *ctx, const DevEnv &env, size_t opLen,
    uint32_t blockDim, const std::string &cbSoName)
{
    ctx->opLen = opLen;
    ctx->cbHash = std::hash<std::string>()(cbSoName);
    ctx->blockDim = blockDim;
    ctx->aicCnt = env.aicDim;
    ctx->aivCnt = env.aivDim;
    ctx->devId = env.devId;
    ctx->ioCapacity = OpHandle::kIoCapacity;
}

int mega_init_ctx(DevEnv &env, OpHandle oh[], size_t opLen, uint32_t blockDim, const std::string &cb, void* cbData,
                  size_t cbDataSize, aclrtStream aicpuStream, bool refreshCtx)
{
    int ret;
    FILE *fp;
    const std::string cbSoName = cb + std::to_string(env.devId);
    mk_info("[mega_init_ctx] devId=%u aicDim=%ld aivDim=%ld vdc=%ld blockDim=%u\n",
        env.devId, env.aicDim, env.aivDim, env.aivDim / std::max(env.aicDim, 1L), blockDim);
    
    if (refreshCtx) {
        // Non-blocking stream ordering: aicStream's subsequent async ops (memcpy,
        // memset, kernel launch) will wait for the previous launch to complete.
        // The host is NOT blocked here — it continues immediately to queue more
        // ops. This replaces the old aclrtSynchronizeStream which blocked the host.
        // On the very first launch evPrevLaunch has never been recorded; stream
        // wait on an unrecorded event is a no-op (same pattern as env.ev at line 168).
        MK_ASSERT(0 == aclrtStreamWaitEvent(env.aicStream, env.evPrevLaunch));
        env.cbDataCopied = false;
        env.scoreboardPreCleared = false;
        env.ctxCopied = false;
    }
    
    if (cbData != nullptr && !env.cbDataCopied) {
        env.cbDependScoreBoardOffset = *((uint64_t*)cbData);
        env.cbDependScoreBoardSize = (*((uint64_t*)cbData + 1)) * 64;
        mk_info("[mega_init_ctx] cbDependScoreBoardOffset = %llu, cbDependScoreBoardSize = %llu, env.cbData: %llx\n", 
            env.cbDependScoreBoardOffset, env.cbDependScoreBoardSize, env.cbData);
        if (cbDataSize > env.cbDataCapacity) { // 对于比当前cbDataCapacity小的场景就不再重新申请了
            // Host-side aclrtFree requires the device to have finished using the old
            // cbData buffer. The stream wait above only orders device-side operations;
            // the host still needs to block before calling aclrtFree. We use
            // aclrtSynchronizeEvent (lighter than aclrtSynchronizeStream — only waits
            // for the evPrevLaunch recording point, not all queued ops on the stream).
            // On first launch evPrevLaunch is unrecorded; aclrtSynchronizeEvent returns
            // immediately, which is safe since the buffer was just malloc'd, never used.
            MK_ASSERT(0 == aclrtSynchronizeEvent(env.evPrevLaunch));
            aclrtFree(env.cbData);
            MK_ASSERT(0 == aclrtMalloc(&env.cbData, cbDataSize, ACL_MEM_MALLOC_HUGE_FIRST));
            mk_info("[mega_init_ctx] Reallocated cbData to %zu bytes\n", cbDataSize);
            env.cbDataCapacity = cbDataSize;
        }

        MK_ASSERT(0 == aclrtMemcpyAsync(env.cbData, cbDataSize, cbData, cbDataSize,
                                        ACL_MEMCPY_HOST_TO_DEVICE, env.aicStream));
        env.cbDataCopied = true;
    } else if (env.cbDependScoreBoardSize > 0) {
        if (!env.scoreboardPreCleared) {
            // First launch: scoreboard not yet pre-cleared by a previous launch's tail work.
            // Use async memset to avoid blocking the host thread.
            MK_ASSERT(0 == aclrtMemsetAsync(reinterpret_cast<void*>(reinterpret_cast<uint8_t*>(env.cbData) + env.cbDependScoreBoardOffset),
                env.cbDependScoreBoardSize, 0, env.cbDependScoreBoardSize, env.aicStream));
        }
        // When scoreboardPreCleared==true, scoreboard was already zeroed at the end
        // of the previous launch via async memset — nothing to do here.
    } else {
        std::cerr << "MEGA Error: env.cbDependScoreBoardSize is: " << env.cbDependScoreBoardSize << std::endl;
        return -1;
    }
    
    if ((!env.ctxCopied) || refreshCtx) {
        if (!g_aicCopyBuf) {
            aclrtMallocHost(&g_aicCopyBuf, MEGA_MAX_AIC_CTX_SIZE);
        }
        AicCtx *ctx = (AicCtx *)g_aicCopyBuf;
        memset(ctx, 0, offsetof(AicCtx, opCtx));
#if defined(ENABLE_PROFILE) && defined(ENABLE_PROFILE_AICORE)
        ctx->profSts = (Metrics *)env.aicProfSts;
#endif
        ctx->local = (AicLocal *)env.aicLocal;
        
        fill_aic_ctx_meta(ctx, env, opLen, blockDim, cbSoName);
    
        uint64_t fftsAddr{0};
        uint32_t fftsLen{0};
        rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
        ctx->fftsAddr = fftsAddr;

        char *ctx_base = (char*)ctx;
        const size_t ioBytes = sizeof(void *) * OpHandle::kIoCapacity;
        const size_t ioTableBytes = opLen * ioBytes;
        char *io_start = (char*)ALIGN_UP((unsigned long long)&ctx->opCtx[opLen], 8);
        char *args_start = (char*)ALIGN_UP((unsigned long long)(io_start + ioTableBytes), 8);
        env.ioTableOffset = static_cast<uint32_t>(io_start - ctx_base);
        for (size_t i = 0; i < opLen; i++) {
            const OpHandle &x = oh[i];
            OpCtx &y = ctx->opCtx[i];
            ret = get_or_cache_op_addr(x, env, y.addr, y.mix_aiv_offset, i);
            if (ret != 0) {
                return ret;
            }
            char *io_ptr = io_start + i * ioBytes;
            memcpy(io_ptr, x.io, ioBytes);
            y.args_offset = static_cast<uint32_t>(io_ptr - ctx_base);
            y.tiling_offset = static_cast<uint32_t>(args_start - ctx_base);
            y.type = OP_TYPE_CUBE + x.type;
            if (y.args_offset + x.tilingDataSize > MEGA_MAX_AIC_CTX_SIZE) {
                std::cerr << "MEGA Error: args_offset+tilingSize exceed MAX:" << MEGA_MAX_AIC_CTX_SIZE << std::endl;
                return -1;
            }
            memcpy(args_start, x.tilingData, x.tilingDataSize);
            args_start += x.tilingDataSize;
            args_start = reinterpret_cast<char *>(ALIGN_UP((unsigned long long)args_start, 8));
        }

        MK_ASSERT(0 == aclrtMemcpyAsync(env.aicCtx, MEGA_MAX_AIC_CTX_SIZE, ctx, args_start - (char *)ctx,
                                            ACL_MEMCPY_HOST_TO_DEVICE, env.aicStream));
        env.ctxCopied = true;
    } else {
        auto *ctx = (AicCtx *)g_aicCopyBuf;
        const size_t ioBytes = sizeof(void *) * OpHandle::kIoCapacity;
        const size_t ioTableBytes = opLen * ioBytes;
        char *io_start = (char *)g_aicCopyBuf + env.ioTableOffset;
        for (size_t i = 0; i < opLen; i++) {
            memcpy_s(io_start + i * ioBytes, ioBytes, oh[i].io, ioBytes);
        }
        MK_ASSERT(0 == aclrtMemcpyAsync((char *)env.aicCtx + env.ioTableOffset, ioTableBytes, io_start, ioTableBytes,
                                        ACL_MEMCPY_HOST_TO_DEVICE, env.aicStream));
    }
    size_t clearSize = (env.aicDim + env.aivDim) * sizeof(AicLocal);

#if defined(ENABLE_PROFILE) && defined(ENABLE_PROFILE_AICORE)
    clearSize = (env.aicDim + env.aivDim) * sizeof(Metrics);
    MK_ASSERT(0 == aclrtMemsetAsync(env.aicProfSts, clearSize, 0, clearSize, env.aicStream));
#endif
    MK_ASSERT(0 == aclrtRecordEvent(env.ev, env.aicStream));
    if(env.cbMap.find(cb) == env.cbMap.end()) {
        // 第一次调用
        fp = fopen(cb.c_str(), "r");
        if (!fp) {
            std::cerr << "MEGA Error: cannot open callback library: " << cb << " (errno=" << errno << ")" << std::endl;
            return -1;
        }
        fseek(fp, 0, SEEK_END);
        size_t size = ftell(fp);
        CbLoadArgs *args = (CbLoadArgs *)malloc(sizeof(CbLoadArgs) + size);
        args->bufSize = size;
        fseek(fp, 0, SEEK_SET);
        if (fread(args->soBuf, size, 1, fp) != 1) {
            std::cerr << "MEGA Error: fread failed for callback library: " << cb << std::endl;
            fclose(fp);
            free(args);
            return -1;
        }
        fclose(fp);

        strcpy(args->kernelName, "loadCb");
        strcpy(args->soName, "libaicpu_manager.so");
        args->hash = std::hash<std::string>()(cbSoName);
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
                    aclrtStream aicpuStream, const std::string &cb, void *cbData,
                    size_t cbDataSize, uint32_t flags, bool refreshCtx) {
    int ret;
    std::lock_guard<std::mutex> lk(g_mutex);
    int32_t devId;
    if((ret = aclrtGetDevice(&devId))){
        mk_err("mega get devID wrong\n");
        return ret;
    }

    // init device
    if((ret = mega_init_device(devId))){
        mk_err("mega init device wrong\n");
        return ret;
    }
    DevEnv &env = g_devEnv[devId];

    // init ctx
    if (ret = mega_init_ctx(env, oh, opLen, blockDim, cb, cbData, cbDataSize, aicpuStream, refreshCtx)) {
        mk_err("mega init ctx wrong\n");
        return ret;
    }
    // launch aicore
    if (ret = mega_launch_aicore(env, blockDim)){
        mk_err("mega launch aicore error\n");
        return ret;
    }

    // launch aicpu
    if (ret = mega_launch_aicpu(env, aicpuBlockDim, aicpuStream, cbData, flags)) {
        mk_err("mega launch aicpu error\n");
        return ret;
    }
#ifdef ENABLE_TENSOR_DUMP
    // not enable LAUNCH_MAGA_SYNC by default
    // wait for aicore and aicpu to finish
    aclrtSynchronizeStream(g_devEnv[devId].aicStream);
    aclrtSynchronizeStream(aicpuStream);
#else
    MK_ASSERT(0 == aclrtRecordEvent(env.ev, aicpuStream));
    MK_ASSERT(0 == aclrtStreamWaitEvent(g_devEnv[devId].aicStream, env.ev));
#endif

    // ── Deferred scoreboard pre-clear for next launch ──
    // After aicore kernel + aicpu both complete, asynchronously zero the scoreboard
    // region on aicStream. Stream ordering guarantees the memset runs after both
    // aicore and aicpu finish, so the current launch's scoreboard writes are safe.
    // The next aclrtLaunchMega will find scoreboardPreCleared==true and skip the
    // synchronous memset that previously blocked the host.
    if (env.cbDependScoreBoardSize > 0) {
        MK_ASSERT(0 == aclrtMemsetAsync(
            reinterpret_cast<void*>(reinterpret_cast<uint8_t*>(env.cbData) + env.cbDependScoreBoardOffset),
            env.cbDependScoreBoardSize, 0, env.cbDependScoreBoardSize, env.aicStream));
        env.scoreboardPreCleared = true;
    }

    // ── Record event for next launch's refreshCtx ──
    // Marks the tail of this launch on aicStream. The next aclrtLaunchMega with
    // refreshCtx=true will aclrtStreamWaitEvent on this instead of blocking the
    // host with aclrtSynchronizeStream. Must be recorded AFTER all aicStream ops
    // (including the deferred scoreboard memset above) are queued.
    MK_ASSERT(0 == aclrtRecordEvent(env.evPrevLaunch, env.aicStream));

    mk_info("aclrtLaunchMega OK\n");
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
        mk_err("mega get devID wrong\n");
        return ret;
    }
 
    DevEnv &env = g_devEnv[devId];
 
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
    mk_info("start aicpu_mq_agent !\n");
    ret = rtAicpuKernelLaunchExWithArgs(
        rtKernelType_t::KERNEL_TYPE_AICPU_KFC, "PK_AICPU", aicpuBlockDim, &rtArgs, NULL, (rtStream_t)aicpuStream, 0);
    if (ret) {
        mk_err("%s aicpu launch error\n", __func__);
        return ret;
    }
    mk_info("start aicpu_mq_agent done !\n");
    return 0;
}


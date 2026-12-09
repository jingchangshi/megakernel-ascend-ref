#include "megakernel.h"
#include "host_prof.h"
#include "launch_plan/static_completion.h"
#include "launch_plan/static_counter.h"
#include "launch_plan/static_counter_layout.h"
#include "launch_plan/static_notify.h"
#include "launch_plan/static_wait.h"
#include "securec.h"
#include "static_profile.h"
#include "profile_export.h"
#include "detail/static_runtime.h"
#include "detail/kernel_binary.h"
#include "tracer.h"
#include "utils.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <climits>
#include <dlfcn.h>
#include <driver/ascend_hal.h>
#include <iostream>
#include <map>
#include <mutex>
#include <pthread.h>
#include <runtime/runtime/dev.h>
#include <runtime/runtime/kernel.h>
#include <runtime/runtime/rt_ffts.h>
#include <sstream>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

uint64_t rdtsc_resolution_hz = 0;

extern "C" {
__attribute__((weak)) void *__dso_handle = nullptr;
}

using DevPtr = void *;


std::mutex g_mutex;

// SGLang flushes host records before converting a completed profile session.
extern "C" __attribute__((visibility("default"))) void mkDumpHostProfile()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    host_prof_dump();
}

namespace {
struct RuntimeProfileOptions {
    bool enabled;
    bool aicore;
    int32_t filterLevel;
};

RuntimeProfileOptions runtimeProfileOptions()
{
    // SGLang changes these variables through start_profile/stop_profile after
    // graph warmup. Refresh on every launch, including cached graph replays.
    host_prof_configure();
    return {bool(g_host_prof_enabled),
        bool(host_prof_env_enabled("ENABLE_PROFILE_AICORE")), g_host_prof_filter_level};
}
} // namespace


void *g_aicCopyBuf = nullptr;

#define DEVICE_NUM 16
struct tagRegBaseAddr {
    bool flag;
    uint64_t regBaseAddr;
    tagRegBaseAddr() : flag(false), regBaseAddr(0) {}
};
tagRegBaseAddr regBaseAddrArray[DEVICE_NUM];

struct DevEnv {
    aclrtStream aicStream = NULL;
    std::unordered_set<std::string> cbMap;
    struct OpInfo {
        void *addr;
        int64_t mix_aiv_offset;
    };
    std::unordered_map<std::string, OpInfo> opMap;

    aclrtEvent ev;
    // Joins the AICore and AICPU streams without blocking the host.  `ev`
    // carries the AICPU completion to the private AICore stream; `doneEv`
    // then carries the joined completion back to the caller's stream.
    aclrtEvent doneEv;
    // Caller-side producers must finish before the persistent AICore launch
    // can occupy the device and wait for the caller-stream AICPU scheduler.
    aclrtEvent inputReadyEv = nullptr;

    void *aicHdl = nullptr;
    DevPtr aicCtx = nullptr;
    DevPtr aicLocal = nullptr;
    DevPtr cbData = nullptr;
    // Per-core cond region (MEGA_COND_REGION_SIZE bytes). Allocated once and reset
    // on the AICore stream before every kernel launch. Holds one int32 completion
    // counter per globalBlockID (4 bytes/core; A5 atomicAdd; unused on A3).
    DevPtr condRegion = nullptr;
    uint64_t cbDependScoreBoardOffset = 0;
    uint64_t cbDependScoreBoardSize = 0;

    bool ctxCopied = false;
    bool cbDataCopied = false;
    bool scoreboardPreCleared = false; // true when scoreboard has been async-zeroed at end of previous launch
    struct GraphContextState {
        DevPtr aicCtx = nullptr;
        DevPtr cbData = nullptr;
        // Draft and target cached graphs can be in flight concurrently. Keep
        // their stream-join events graph-local so alternating replays never
        // re-record an event that still belongs to the preceding graph.
        aclrtEvent ev = nullptr;
        aclrtEvent doneEv = nullptr;
        aclrtEvent inputReadyEv = nullptr;
        uint64_t cbDependScoreBoardOffset = 0;
        uint64_t cbDependScoreBoardSize = 0;
        bool ctxCopied = false;
        bool cbDataCopied = false;
        bool scoreboardPreCleared = false;
        size_t opLen = 0;
        size_t cbDataSize = 0;
        uint32_t blockDim = 0;
        uint32_t ioTableOffset = 0;
        uint32_t cbDataCapacity = 0;
    };
    // A draft/verify pipeline alternates Sessions on every decode step. Keep
    // their immutable AicCtx and callback buffers resident independently;
    // only the graph's IO address table needs refreshing on a cache hit.
    std::unordered_map<uint64_t, GraphContextState> graphContexts;
    uint64_t activeGraphId = 0;
    size_t activeOpLen = 0;
    size_t activeCbDataSize = 0;
    uint32_t activeBlockDim = 0;
    uint32_t ioTableOffset = 0;
    DevPtr aicProfSts = nullptr;
    DevPtr aicpuProfileEvents = nullptr;
    DevPtr aicpuProfileCounts = nullptr;
    uint32_t aicpuProfileDim = 0;
    uint32_t profileFlags = 0;
    int32_t profileFilterLevel = 0;

    int64_t aicDim, aivDim;
    uint32_t devId;
    uint32_t cbDataCapacity;
    bool inited = false;
    bool faulted = false;
    // addresses keyed by devId, so the 36-iteration loop only needs to run
    std::vector<uint64_t> dav3510Regs;
    bool dav3510RegsCached = false;
    DevEnv() {}
} g_devEnv[16];

void save_active_graph_context(DevEnv &env)
{
    auto &state = env.graphContexts[env.activeGraphId];
    state.aicCtx = env.aicCtx;
    state.cbData = env.cbData;
    state.ev = env.ev;
    state.doneEv = env.doneEv;
    state.inputReadyEv = env.inputReadyEv;
    state.cbDependScoreBoardOffset = env.cbDependScoreBoardOffset;
    state.cbDependScoreBoardSize = env.cbDependScoreBoardSize;
    state.ctxCopied = env.ctxCopied;
    state.cbDataCopied = env.cbDataCopied;
    state.scoreboardPreCleared = env.scoreboardPreCleared;
    state.opLen = env.activeOpLen;
    state.cbDataSize = env.activeCbDataSize;
    state.blockDim = env.activeBlockDim;
    state.ioTableOffset = env.ioTableOffset;
    state.cbDataCapacity = env.cbDataCapacity;
}

void load_graph_context(DevEnv &env, uint64_t graphId,
                        const DevEnv::GraphContextState &state)
{
    env.aicCtx = state.aicCtx;
    env.cbData = state.cbData;
    env.ev = state.ev;
    env.doneEv = state.doneEv;
    env.inputReadyEv = state.inputReadyEv;
    env.cbDependScoreBoardOffset = state.cbDependScoreBoardOffset;
    env.cbDependScoreBoardSize = state.cbDependScoreBoardSize;
    env.ctxCopied = state.ctxCopied;
    env.cbDataCopied = state.cbDataCopied;
    env.scoreboardPreCleared = state.scoreboardPreCleared;
    env.activeGraphId = graphId;
    env.activeOpLen = state.opLen;
    env.activeCbDataSize = state.cbDataSize;
    env.activeBlockDim = state.blockDim;
    env.ioTableOffset = state.ioTableOffset;
    env.cbDataCapacity = state.cbDataCapacity;
}

int activate_graph_context(DevEnv &env, uint64_t graphId)
{
    if (env.activeGraphId == graphId) {
        return 0;
    }

    save_active_graph_context(env);
    auto found = env.graphContexts.find(graphId);
    if (found != env.graphContexts.end()) {
        load_graph_context(env, graphId, found->second);
        return 0;
    }

    DevEnv::GraphContextState state;
    MK_ASSERT(0 == aclrtMalloc(&state.aicCtx, MEGA_MAX_AIC_CTX_SIZE,
                               ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(0 == aclrtMalloc(&state.cbData, MEGA_DEFAULT_CB_CTX_SIZE,
                               ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(0 == aclrtCreateEventExWithFlag(&state.ev, ACL_EVENT_SYNC));
    MK_ASSERT(0 == aclrtCreateEventExWithFlag(&state.doneEv, ACL_EVENT_SYNC));
    MK_ASSERT(0 == aclrtCreateEventExWithFlag(&state.inputReadyEv, ACL_EVENT_SYNC));
    state.cbDataCapacity = MEGA_DEFAULT_CB_CTX_SIZE;
    auto inserted = env.graphContexts.emplace(graphId, state);
    load_graph_context(env, graphId, inserted.first->second);
    return 0;
}

int mega_register_kernel(void **hdl)
{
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

// ACL/RT report the logical device id inside ASCEND_RT_VISIBLE_DEVICES, while
// HAL interfaces (halResMap / halMemCtl) and the AICPU side address the
// configured physical id. Map through the runtime helper the same way the
// CATLASS tuner does; without the env var both ids are identical.
static uint32_t physical_device_id(uint32_t logicalDeviceId)
{
    if (getenv("ASCEND_RT_VISIBLE_DEVICES") == nullptr) {
        return logicalDeviceId;
    }
    int32_t visible = static_cast<int32_t>(logicalDeviceId);
    rtError_t ret = rtGetVisibleDeviceIdByLogicDeviceId(
        static_cast<int32_t>(logicalDeviceId), &visible);
    if (ret != 0) {
        mk_err("rtGetVisibleDeviceIdByLogicDeviceId(logical=%u) failed %d; "
               "using the logical id\n", logicalDeviceId, static_cast<int>(ret));
        return logicalDeviceId;
    }
    return static_cast<uint32_t>(visible);
}

int mega_init_device(uint32_t devId)
{
    mk_logger_init();
    MK_ASSERT(devId < sizeof(g_devEnv) / sizeof(g_devEnv[0]));
    auto &env = g_devEnv[devId];
    if (env.inited) {
        return 0;
    }
    mega_register_kernel(&env.aicHdl);

    // HAL/AICPU consumers take the physical id; keep the logical devId above
    // for the array slot and the RT device queries below.
    env.devId = physical_device_id(devId);
    MK_ASSERT(0 == aclrtCreateStream(&env.aicStream));
    MK_ASSERT(0 == aclrtMalloc(&env.aicCtx, MEGA_MAX_AIC_CTX_SIZE, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(0 == rtGetDeviceInfo(devId, RT_MODULE_TYPE_AICORE, INFO_TYPE_CORE_NUM, &env.aicDim));
    MK_ASSERT(0 == rtGetDeviceInfo(devId, RT_MODULE_TYPE_VECTOR_CORE, INFO_TYPE_CORE_NUM, &env.aivDim));
    mk_info("[mega_init_device] devId=%u aicDim=%ld aivDim=%ld vdc=%ld\n",
        devId, env.aicDim, env.aivDim, env.aivDim / env.aicDim);
    fflush(stdout);
    if (g_logfp) {
        fprintf(g_logfp, "[mega_init_device] devId=%u aicDim=%ld aivDim=%ld vdc=%ld\n", devId, env.aicDim, env.aivDim,
                env.aivDim / env.aicDim);
        fflush(g_logfp);
    }
    MK_ASSERT(0 == aclrtMalloc(&env.aicLocal, std::max(env.aicDim + env.aivDim, 2 * env.aivDim) * sizeof(AicLocal), ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(0 == aclrtMalloc(&env.cbData, MEGA_DEFAULT_CB_CTX_SIZE, ACL_MEM_MALLOC_HUGE_FIRST));
    env.cbDataCapacity = MEGA_DEFAULT_CB_CTX_SIZE;
    // Persistent A5 cond region: one int32 counter per core.
    // cond region: 每核独占 4 字节 int32 槽 (4B/core), 故总核数 * 4 必须 ≤ region 大小。
    // Allocated & zeroed ONCE here (survives all graph switches; re-zeroed per launch on aicStream)。
    // A5 atomicAdd 整字累加; A3 使用 COND 寄存器，此区域仅保留统一的分配布局。
    MK_ASSERT(static_cast<uint64_t>(env.aicDim + env.aivDim) * 4UL <= MEGA_COND_REGION_SIZE);
    MK_ASSERT(0 == aclrtMalloc(&env.condRegion, MEGA_COND_REGION_SIZE, ACL_MEM_MALLOC_HUGE_FIRST));
    MK_ASSERT(0 == aclrtMemsetAsync(env.condRegion, MEGA_COND_REGION_SIZE, 0, MEGA_COND_REGION_SIZE, env.aicStream));
    MK_ASSERT(0 == aclrtCreateEventExWithFlag(&env.ev, ACL_EVENT_SYNC));
    MK_ASSERT(0 == aclrtCreateEventExWithFlag(&env.doneEv, ACL_EVENT_SYNC));
    MK_ASSERT(0 == aclrtCreateEventExWithFlag(&env.inputReadyEv, ACL_EVENT_SYNC));
    env.inited = true;
    return 0;
}

uint64_t get_register_base_addr(int32_t deviceId)
{
    if (deviceId < 0 || deviceId >= DEVICE_NUM) {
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
    inMapPara.devid = static_cast<uint32_t>(deviceId);
    inMapPara.addr_type = ADDR_MAP_TYPE_REG_AIC_CTRL;  // ADDR_MAP_TYPE_REG_AIC_CTRL == 2
    auto ret = halFunc(0, reinterpret_cast<void *>(&inMapPara), sizeof(struct AddrMapInPara),
                       reinterpret_cast<void *>(&outMapPara), nullptr);
    if (ret != 0) {
        mk_err("Map reg addr fail, maybe others are using current device. (ret=%d)\n", ret);
        return 0;
    }
    regBaseAddrArray[deviceId].regBaseAddr = outMapPara.ptr;
    regBaseAddrArray[deviceId].flag = true;
    return outMapPara.ptr;
}

int get_register_base_addr_dav3510(DevEnv &env, std::vector<uint64_t> &regs)
{
    if (env.dav3510RegsCached) {
        regs = env.dav3510Regs;
        return 0;
    }

    constexpr uint32_t AICORE_PER_DIE = 18;
    constexpr uint32_t AIV_BASE_OFFSET = 18;
    constexpr uint32_t SUB_CORE_PER_DIE = AICORE_PER_DIE * SUB_CORE_PER_AICORE; // 18 * 3 = 54

    constexpr unsigned long SUB_CORE_STRIDE = 0x100000ULL;
    constexpr unsigned long AIV_STRIDE = SUB_CORE_STRIDE; // 0x100000
    constexpr unsigned long AIV_SECOND_STRIDE = 2 * SUB_CORE_STRIDE; // 0x200000
    constexpr size_t MAX_INDEX = DAV_3510::MAX_CORE * SUB_CORE_PER_AICORE; // 36 * 3 = 108

    HOST_PROF_BEGIN_L(dav3510_dlsym_halResMap, 3)
    auto halFunc = (int (*)(unsigned int devId, struct res_map_info *res_info, unsigned long *va,
        unsigned int *len))dlsym(nullptr, "halResMap");
    HOST_PROF_END_L(dav3510_dlsym_halResMap, 3)
    if (halFunc == nullptr) {
        mk_err("halResMap symbol not found.\n");
        return -1;
    }
    unsigned int devId = env.devId; // physical id (mapped in mega_init_device)

    struct res_map_info mapInfo;
    mapInfo.target_proc_type = tagProcType::PROCESS_CP1;
    mapInfo.res_type = res_map_type::RES_AICORE;
    mapInfo.flag = 0;
    mapInfo.rsv[0] = 0;

    std::vector<uint64_t> localRegs(MAX_INDEX, 0); // 108
    HOST_PROF_BEGIN_L(dav3510_halResMap_loop, 3)
    for (uint32_t coreIndex = 0; coreIndex < DAV_3510::MAX_CORE; coreIndex++) {
        mapInfo.res_id = coreIndex;
        unsigned long mapAddr = 0;
        unsigned int len = 0x300000;
        int ret = halFunc(devId, &mapInfo, &mapAddr, &len);
        if (ret != 0 || mapAddr == 0 || len < 0x300000U) {
            mk_err("halResMap failed (physicalDevId=%u, coreIndex=%u, ret=%d, mapAddr=0x%lx, len=0x%x)\n",
                   devId, coreIndex, ret, mapAddr, len);
            return ret != 0 ? ret : -1;
        }
        uint32_t dieIdx = coreIndex / AICORE_PER_DIE; // 0-1
        uint32_t localIdx = coreIndex % AICORE_PER_DIE; // 0-17
        uint32_t dieBase = dieIdx * SUB_CORE_PER_DIE; // 54

        uint32_t aicoreIndex = dieBase + localIdx;
        uint32_t aivFirstIndex = dieBase + AIV_BASE_OFFSET + localIdx * 2;
        uint32_t aivSecondIndex = aivFirstIndex + 1;
        mk_debug("coreIndex = %d, aicoreIndex = %d, mapAddr = %llx\n", coreIndex,  aicoreIndex, mapAddr);
        // aic
        localRegs[aicoreIndex] = mapAddr;
        // first aiv
        mk_debug("coreIndex = %d, aivFirstIndex = %d, mapAddr = %llx\n", coreIndex,  aivFirstIndex, mapAddr + AIV_STRIDE);

        localRegs[aivFirstIndex] = mapAddr + AIV_STRIDE;
        // second aiv
        mk_debug("coreIndex = %d, aivSecondIndex = %d, mapAddr = %llx\n", coreIndex,  aivSecondIndex, mapAddr + AIV_SECOND_STRIDE);

        localRegs[aivSecondIndex] = mapAddr + AIV_SECOND_STRIDE;
    }
    HOST_PROF_END_L(dav3510_halResMap_loop, 3)
    env.dav3510Regs = std::move(localRegs);
    env.dav3510RegsCached = true;
    regs = env.dav3510Regs;
    return 0;
}

namespace {

int prepareAicpuProfile(DevEnv &env, AicpuCtxArgs &args, uint32_t aicpuBlockDim, aclrtStream aicpuStream)
{
    if (env.profileFlags & MEGA_PROFILE_AICPU) {
        if (aicpuBlockDim == 0 || aicpuBlockDim > MAX_CPU_DIM) {
            return ACL_ERROR_INVALID_PARAM;
        }
        if (env.aicpuProfileDim < aicpuBlockDim) {
            if (env.aicpuProfileEvents) {
                MK_ASSERT(0 == aclrtFree(env.aicpuProfileEvents));
            }
            if (env.aicpuProfileCounts) {
                MK_ASSERT(0 == aclrtFree(env.aicpuProfileCounts));
            }
            MK_ASSERT(0 == aclrtMalloc(&env.aicpuProfileEvents,
                static_cast<size_t>(aicpuBlockDim) * PROFILE_SPACE, ACL_MEM_MALLOC_HUGE_FIRST));
            MK_ASSERT(0 == aclrtMalloc(&env.aicpuProfileCounts,
                aicpuBlockDim * sizeof(uint64_t), ACL_MEM_MALLOC_HUGE_FIRST));
            env.aicpuProfileDim = aicpuBlockDim;
        }
        args.profileEvents = env.aicpuProfileEvents;
        args.profileCounts = static_cast<uint64_t *>(env.aicpuProfileCounts);
        // A missing publication (for example an older manager package) must
        // fail validation rather than silently drop the AICPU trace.
        MK_ASSERT(0 == aclrtMemsetAsync(env.aicpuProfileCounts,
            aicpuBlockDim * sizeof(uint64_t), 0xff, aicpuBlockDim * sizeof(uint64_t), aicpuStream));
    }
    return 0;
}

} // namespace

int mega_launch_aicpu(DevEnv &env, uint32_t aicpuBlockDim, aclrtStream aicpuStream, void *cbData, uint32_t flags, uint64_t graphId)
{
    HOST_PROF_BEGIN_L(mega_launch_aicpu_prepare, 2)
    int ret = 0;
    if ((ret = aclrtStreamWaitEvent(aicpuStream, env.ev))) {
        return ret;
    }
    AicpuCtxArgs args{};
    strcpy_s(args.kernelName, sizeof(args.kernelName), "testFunc");
    strcpy_s(args.soName, sizeof(args.soName), "libaicpu_manager.so");
    args.cbData = env.cbData;
    args.ctx = (AicCtx *)env.aicCtx;
    args.aicpuDim = aicpuBlockDim;
    args.flags = flags;
    args.condRegion = env.condRegion;
    args.graphId = graphId;
    args.kernel_type = 2;  // pk_main is registered with RT_DEV_BINARY_MAGIC_ELF (MIX)
    if ((ret = prepareAicpuProfile(env, args, aicpuBlockDim, aicpuStream))) {
        return ret;
    }
#ifdef ENABLE_PLATFORM_A3
    args.regBaseAddr = get_register_base_addr(static_cast<int32_t>(env.devId));
    if (args.regBaseAddr == 0) {
        return -1;
    }
#endif

#ifdef ENABLE_PLATFORM_A5
    mk_info("ENABLE_PLATFORM_A5 \n");
    std::vector<uint64_t> regs;
    ret = get_register_base_addr_dav3510(env, regs);
    if (ret != 0) {
        mk_err("get_register_base_addr_dav3510 failed: ret=%d\n", ret);
        return ret;
    }
    mk_info("regs.size() = %d \n", regs.size());
    if (0 < regs.size() && regs.size() <= DAV_3510::MAX_CORE * 3) {
        for (int i = 0; i < regs.size() ; ++i) {
            args.regsAddr[i] = regs[i];
            mk_debug("regs[%d] = %llx\n", i, regs[i]);
        }
    }
#endif

    rtAicpuArgsEx_t rtArgs;
    memset_s(&rtArgs, sizeof(rtArgs), 0, sizeof(rtArgs));
    rtArgs.args = &args;
    rtArgs.argsSize = sizeof(args);
    rtArgs.kernelNameAddrOffset = offsetof(struct AicpuCtxArgs, kernelName);
    rtArgs.soNameAddrOffset = offsetof(struct AicpuCtxArgs, soName);
    HOST_PROF_END_L(mega_launch_aicpu_prepare, 2)
    ret = rtAicpuKernelLaunchExWithArgs(rtKernelType_t::KERNEL_TYPE_AICPU, "LOADCB_AICPU", aicpuBlockDim, &rtArgs, NULL,
                                        (rtStream_t)aicpuStream, 0);
    if (ret) {
        mk_err("%s aicpu launch error\n", __func__);
        return ret;
    }
    return 0;
}

int mega_launch_aicore(const DevEnv &env, uint32_t blockDim)
{
    HOST_PROF_BEGIN_L(mega_launch_aicore_prepare, 2)
    int ret;

    rtArgsEx_t rtArgs;
    memset_s(&rtArgs, sizeof(rtArgs), 0, sizeof(rtArgs));
    rtArgs.args = (void *)&env.aicCtx;
    rtArgs.argsSize = sizeof(void *);
    HOST_PROF_END_L(mega_launch_aicore_prepare, 2)
    if ((ret = rtKernelLaunchWithHandleV2(env.aicHdl, 0, blockDim, &rtArgs, NULL, (rtStream_t)env.aicStream, NULL))) {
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
        std::string addrStr;
        std::string flagStr;
        std::string symbolStr;
        if (!(iss >> addrStr)) {
            continue;
        }
        if (!(iss >> flagStr)) {
            continue;
        }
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

    offset = static_cast<int64_t>(targetAddr) - static_cast<int64_t>(baseAddr);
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
    std::string impl_suffix = is_triton_op_type(handle.kernel_type) ? "" : "_impl";
    if (is_aiv_op_type(handle.kernel_type) || is_aic_op_type(handle.kernel_type)) { // 0:aic 1:aiv
        ret = parse_nm_result(result, name, name + impl_suffix, addrOffset);
        mixAivOffset = 0;
    } else if (is_mix_op_type(handle.kernel_type)) {
        const std::string kernelAic = name + "_mix_aic";

        // A5/new compiler symbols:
        //   op_mix_aic
        //   op_impl.cube
        //   op_impl.vector
        const std::string cubeImpl = name + impl_suffix + ".cube";
        const std::string vectorImpl = name + impl_suffix + ".vector";

        // A3/old compiler symbols:
        //   op_mix_aic
        //   op_impl_mix_aic
        //   op_impl_mix_aiv
        const std::string oldAicImpl = name + impl_suffix + "_mix_aic";
        const std::string oldAivImpl = name + impl_suffix + "_mix_aiv";

        const bool hasCubeImpl = result.find(cubeImpl) != std::string::npos;
        const bool hasVectorImpl = result.find(vectorImpl) != std::string::npos;
        if (hasCubeImpl && hasVectorImpl) {
            // A5/new toolchain.
            ret = parse_nm_result(result, kernelAic, cubeImpl, addrOffset);

            ret = ret && parse_nm_result(result, cubeImpl, vectorImpl, mixAivOffset);
        } else {
            // A3/old toolchain.
            ret = parse_nm_result(result, kernelAic, oldAicImpl, addrOffset);

            ret = ret && parse_nm_result(result, oldAicImpl, oldAivImpl, mixAivOffset);
        }
    } else {
        ret = false;
    }
    return ret;
}

int load_op_binary(const OpHandle &handle, void *&buf, long &size)
{
    buf = nullptr;
    size = 0;
    mk_info("open op:%s", handle.objectPath);
    char resolvedPath[PATH_MAX];
    if (realpath(handle.objectPath, resolvedPath) == nullptr) {
        std::cerr << "MEGA Error: cannot resolve path " << handle.objectPath << std::endl;
        return -1;
    }
    FILE *fp = fopen(resolvedPath, "r");
    if (!fp) {
        std::cerr << "MEGA Error: cannot open " << handle.objectPath << " errno=" << errno << std::endl;
        return -1;
    }
    fseek(fp, 0, SEEK_END);
    size = ftell(fp);
    buf = malloc(size);
    if (buf == nullptr) {
        std::cerr << "MEGA Error: malloc failed for " << handle.objectPath << std::endl;
        fclose(fp);
        return -1;
    }
    fseek(fp, 0, SEEK_SET);
    if (fread(buf, size, 1, fp) != 1) {
        std::cerr << "MEGA Error: fread failed for " << handle.objectPath << std::endl;
        fclose(fp);
        free(buf);
        buf = nullptr;
        return -1;
    }
    fclose(fp);
    return 0;
}

std::string get_op_cache_key(const OpHandle &handle)
{
    return std::string(handle.kernelName) + "\n" + handle.objectPath;
}

std::string get_op_registration_name(const OpHandle &handle)
{
    // Triton constexpr configurations keep the same ELF symbol name while
    // living in different object files.  The runtime stub registry therefore
    // needs an object-qualified key; kernelInfoExt below remains the real ELF
    // symbol used to resolve the function inside that object.
    std::ostringstream name;
    name << "mk_op_" << std::hex << std::hash<std::string>{}(get_op_cache_key(handle));
    return name.str();
}

int register_op_kernel(const OpHandle &handle, void *buf, long size)
{
    uint32_t magic = RT_DEV_BINARY_MAGIC_ELF;
    if (is_aiv_op_type(handle.kernel_type)) {
        magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    }
    rtDevBinary_t binary{
            .magic = magic,
            .version = 0,
            .data = buf,
            .length = static_cast<uint64_t>(size),
    };
    void *binHdl = nullptr;
    aclError rtRet = rtDevBinaryRegister(&binary, &binHdl);
    if (rtRet != ACL_ERROR_NONE) {
        std::cerr << "MEGA Error: rtDevBinaryRegister failed for " << handle.kernelName
                  << " type=" << handle.kernel_type << " ret=" << rtRet << std::endl;
        free(buf);
        return rtRet;
    }
    static int64_t kernelStub = 1;
    const std::string registrationName = get_op_registration_name(handle);
    auto ret = rtFunctionRegister(binHdl, reinterpret_cast<void*>(kernelStub++),
        registrationName.c_str(), handle.kernelName, 0);
    if (ret != ACL_ERROR_NONE) {
        if (ret != ACL_ERROR_RT_KERNEL_DUPLICATE) {
            mk_err("[ERROR] Register kernel %s as %s failed with ret %d.\n",
                handle.kernelName, registrationName.c_str(), ret);
            return ret;
        }
        mk_debug("[WARN] kernel %s has registered before as %s.\n",
            handle.kernelName, registrationName.c_str());
    }
    return 0;
}

int get_stub_base_addr(const OpHandle &handle, void *&baseAddr)
{
    void *stubFunc;
    const std::string registrationName = get_op_registration_name(handle);
    aclError rtRet = rtGetFunctionByName(registrationName.c_str(), &stubFunc);
    if (rtRet != ACL_ERROR_NONE) {
        std::cerr << "MEGA Error: rtGetFunctionByName failed for " << handle.kernelName
                  << " registered as " << registrationName
                  << " ret=" << rtRet << std::endl;
        return rtRet;
    }
    if (rtGetAddrByFun(static_cast<void *>(static_cast<char *>(stubFunc)), &baseAddr)) {
        std::cerr << "MEGA Error: rtGetAddrByFun failed for " << handle.kernelName << std::endl;
        return -1;
    }
    return 0;
}

int register_and_get_base_addr(const OpHandle &handle, void *&baseAddr)
{
    void *buf = nullptr;
    long size = 0;
    int ret = load_op_binary(handle, buf, size);
    if (ret != 0) {
        return ret;
    }
    ret = register_op_kernel(handle, buf, size);
    if (ret != 0) {
        free(buf);
        return ret;
    }
    ret = get_stub_base_addr(handle, baseAddr);
    if (ret != 0) {
        free(buf);
        return ret;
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
    // Correlate device fault PCs with separately registered operator binaries.
    // entry is the registered global symbol, not the ELF image base. Debug only.
    mk_debug("[mega_op_address] kernel=%s object=%s entry=%p impl=%p vector=%p",
        handle.kernelName, handle.objectPath, addr,
        reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(addr) + addrOffset),
        is_mix_op_type(handle.kernel_type)
            ? reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(addr) + addrOffset + mixAivoffset)
            : nullptr);
    addr = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(addr) + addrOffset);
    return 0;
}

int get_or_cache_op_addr(const OpHandle& x, DevEnv& env, void*& addr,
                         int64_t& mix_aiv_offset, size_t op_idx)
{
    // A kernel symbol alone does not identify a particular Triton constexpr
    // specialization; include the compiled object path in the address cache.
    const std::string cacheKey = get_op_cache_key(x);
    auto it = env.opMap.find(cacheKey);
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

    env.opMap.insert({cacheKey, {addr, mix_aiv_offset}});
    return 0;
}

void dump_core_info(const DevEnv &env, uint32_t blockDim)
{
    mk_info("[mega_init_ctx] devId=%u aicDim=%ld aivDim=%ld vdc=%ld blockDim=%u\n",
        env.devId, env.aicDim, env.aivDim, env.aivDim / std::max(env.aicDim, 1L), blockDim);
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
    ctx->profileFlags = env.profileFlags;
    ctx->profileFilterLevel = env.profileFilterLevel;
    // counters 数组在 GM 中的首地址 = cbData 设备地址 + 序列化头部记录的 counters 段偏移.
    // setup_cb_data 先于 setup_or_update_ctx 执行, 故 env.cbData / env.cbDependScoreBoardOffset
    // 在此已就绪. CounterSyncInfo.myCounter/depList 存的是相对此地址的字节偏移, AICore 用
    // countersBase + offset 重建计数器绝对地址 (与 AICPU 侧 g_ctx.counters 完全一致).
    ctx->countersBase = reinterpret_cast<__gm__ uint8_t*>(
        reinterpret_cast<uintptr_t>(env.cbData) + env.cbDependScoreBoardOffset);
}

void init_aic_ctx(AicCtx *ctx, const DevEnv &env, size_t opLen, uint32_t blockDim, const std::string &cb)
{
    memset_s(ctx, offsetof(AicCtx, opCtx), 0, offsetof(AicCtx, opCtx));
    ctx->local = static_cast<AicLocal *>(env.aicLocal);
    ctx->profSts = static_cast<Metrics *>(env.aicProfSts);
    fill_aic_ctx_meta(ctx, env, opLen, blockDim, cb);

    uint64_t fftsAddr{0};
    uint32_t fftsLen{0};
    rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
    ctx->fftsAddr = fftsAddr;
}

int fill_op_ctx_table(DevEnv &env, OpHandle oh[], size_t opLen, AicCtx *ctx,
                      char *io_start, char *&args_start, size_t ioBytes)
{
    char *ctx_base = reinterpret_cast<char *>(ctx);
    env.ioTableOffset = static_cast<uint32_t>(io_start - ctx_base);
    for (size_t i = 0; i < opLen; i++) {
        const OpHandle &x = oh[i];
        OpCtx &y = ctx->opCtx[i];
        int ret = get_or_cache_op_addr(x, env, y.addr, y.mix_aiv_offset, i);
        if (ret != 0) {
            return ret;
        }
        char *io_ptr = io_start + i * ioBytes;
        memcpy_s(io_ptr, ioBytes, x.io, ioBytes);
        y.args_offset = static_cast<uint32_t>(io_ptr - ctx_base);
        y.tiling_offset = static_cast<uint32_t>(args_start - ctx_base);
        y.type = OP_TYPE_CUBE + (static_cast<uint32_t>(x.kernel_type) & OP_TYPE_MASK);
        y.kernel_type = x.kernel_type;
        y.syncMeta = x.unifiedSyncMeta;
        size_t totalCtxSize = static_cast<size_t>(args_start - ctx_base) + x.tilingDataSize;
        if (totalCtxSize > MEGA_MAX_AIC_CTX_SIZE) {
            std::cerr << "MEGA Error: ctx buffer overflow at op " << i
                      << ": cumulative size " << totalCtxSize
                      << " > MEGA_MAX_AIC_CTX_SIZE " << MEGA_MAX_AIC_CTX_SIZE
                      << " (tilingDataSize=" << x.tilingDataSize << ")" << std::endl;
            return -1;
        }
        memcpy_s(args_start, x.tilingDataSize, x.tilingData, x.tilingDataSize);
        args_start += x.tilingDataSize;
        args_start = reinterpret_cast<char *>(ALIGN_UP(reinterpret_cast<uintptr_t>(args_start), 8));
    }
    return 0;
}

int load_and_launch_callback(DevEnv &env, const std::string &cb, const std::string &cbSoName, aclrtStream aicpuStream)
{
    HOST_PROF_BEGIN_L(mega_init_ctx_load_and_launch_prepare, 3)
    int ret = 0;
    char resolvedCbPath[PATH_MAX];
    if (realpath(cb.c_str(), resolvedCbPath) == nullptr) {
        std::cerr << "MEGA Error: cannot resolve path " << cb << std::endl;
        return -1;
    }
    FILE *fp = fopen(resolvedCbPath, "r");
    if (!fp) {
        std::cerr << "MEGA Error: cannot open callback library: " << cb
                  << " (errno=" << errno << ")" << std::endl;
        return -1;
    }
    fseek(fp, 0, SEEK_END);
    size_t size;
    size = static_cast<size_t>(ftell(fp));
    CbLoadArgs *args = reinterpret_cast<CbLoadArgs *>(malloc(sizeof(CbLoadArgs) + size));
    if (args == nullptr) {
        std::cerr << "MEGA Error: malloc failed for callback library: " << cb << std::endl;
        fclose(fp);
        return -1;
    }
    args->bufSize = size;
    fseek(fp, 0, SEEK_SET);
    if (fread(args->soBuf, size, 1, fp) != 1) {
        std::cerr << "MEGA Error: fread failed for callback library: " << cb << std::endl;
        fclose(fp);
        free(args);
        return -1;
    }
    fclose(fp);
    strcpy_s(args->kernelName, sizeof(args->kernelName), "loadCb");
    strcpy_s(args->soName, sizeof(args->soName), "libaicpu_manager.so");
    args->hash = std::hash<std::string>()(cbSoName);
    rtAicpuArgsEx_t rtArgs;
    memset_s(&rtArgs, sizeof(rtArgs), 0, sizeof(rtArgs));
    rtArgs.args = args;
    rtArgs.argsSize = sizeof(CbLoadArgs) + size;
    rtArgs.kernelNameAddrOffset = offsetof(struct CbLoadArgs, kernelName);
    rtArgs.soNameAddrOffset = offsetof(struct CbLoadArgs, soName);
    HOST_PROF_END_L(mega_init_ctx_load_and_launch_prepare, 3)
    ret = rtAicpuKernelLaunchExWithArgs(rtKernelType_t::KERNEL_TYPE_AICPU_KFC, "LOADCB_AICPU", 1, &rtArgs, nullptr, reinterpret_cast<rtStream_t>(aicpuStream), 0);
    if(ret) {
        mk_err("%s aicpu launch error\n", __func__);
    }
    free(args);
    env.cbMap.insert(cb);
    return ret;
}

int setup_or_update_ctx(DevEnv &env, OpHandle oh[], size_t opLen, uint32_t blockDim,
                        const std::string &cbSoName, bool refreshCtx)
{
    if ((!env.ctxCopied) || refreshCtx) {
        if (!g_aicCopyBuf) {
            aclrtMallocHost(&g_aicCopyBuf, MEGA_MAX_AIC_CTX_SIZE);
        }
        AicCtx *ctx = static_cast<AicCtx *>(g_aicCopyBuf);
        init_aic_ctx(ctx, env, opLen, blockDim, cbSoName);

        const size_t ioBytes = sizeof(void *) * OpHandle::kIoCapacity;
        const size_t ioTableBytes = opLen * ioBytes;
        char *io_start = reinterpret_cast<char *>(ALIGN_UP(reinterpret_cast<uintptr_t>(&ctx->opCtx[opLen]), 8));
        char *args_start = reinterpret_cast<char *>(ALIGN_UP(reinterpret_cast<uintptr_t>(io_start + ioTableBytes), 8));
        int ret = fill_op_ctx_table(env, oh, opLen, ctx, io_start, args_start, ioBytes);
        if (ret != 0) {
            return ret;
        }

        size_t totalCtxUsed = args_start - reinterpret_cast<char *>(ctx);
        mk_info("[mega_init_ctx] totalCtxUsed=%zu bytes (%.2f MB), MEGA_MAX_AIC_CTX_SIZE=%zu bytes (%.2f MB), opLen=%zu\n",
                totalCtxUsed, totalCtxUsed / (1024.0 * 1024.0),
                (size_t)MEGA_MAX_AIC_CTX_SIZE, MEGA_MAX_AIC_CTX_SIZE / (1024.0 * 1024.0), opLen);
        MK_ASSERT(0 == aclrtMemcpyAsync(env.aicCtx, MEGA_MAX_AIC_CTX_SIZE, ctx, totalCtxUsed,
                                            ACL_MEMCPY_HOST_TO_DEVICE, env.aicStream));
        env.ctxCopied = true;
    } else {
        // A Session owns a stable LaunchPlan: graphId identifies both the DAG
        // and its bound tensor addresses.  Dynamic inputs are written into
        // those stable buffers by the framework.  Rebuilding and uploading
        // the complete IO table on every replay adds a large H2D transfer
        // (hundreds of KB for GLM-5.2) without changing any address.
    }
    return 0;
}

int setup_cb_data(DevEnv &env, void *cbData, size_t cbDataSize)
{
    if (env.faulted) {
        mk_err("setup_cb_data: device %u is quarantined after a previous failure; refusing buffer free/reuse\n", env.devId);
        return -EIO;
    }
    if (cbData != nullptr && !env.cbDataCopied) {
        env.cbDependScoreBoardOffset = *((uint64_t*)cbData);
        env.cbDependScoreBoardSize = (*((uint64_t*)cbData + 1)) * 64;
        mk_info("[mega_init_ctx] cbDependScoreBoardOffset = %llu, cbDependScoreBoardSize = %llu, env.cbData: %llx\n",
            env.cbDependScoreBoardOffset, env.cbDependScoreBoardSize, env.cbData);
        if (cbDataSize > env.cbDataCapacity) { // 对于比当前cbDataCapacity小的场景就不再重新申请了
            if (env.cbData != nullptr) {
                int syncRet = aclrtSynchronizeStream(env.aicStream);
                if (syncRet != 0) {
                    env.faulted = true;
                    mk_err("setup_cb_data: aclrtSynchronizeStream failed (ret=%d); quarantining cbData instead of freeing\n", syncRet);
                    return syncRet;
                }
                aclrtFree(env.cbData);
                env.cbData = nullptr;
            }
            MK_ASSERT(0 == aclrtMalloc(&env.cbData, cbDataSize, ACL_MEM_MALLOC_HUGE_FIRST));
            mk_info("[mega_init_ctx] Reallocated cbData to %zu bytes\n", cbDataSize);
            env.cbDataCapacity = cbDataSize;
        }
        // 不重新申请的场景由aicStream保证前次提前Memset cbDependScoreBoard和这里的Memcpy的顺序，不需要Sync
        MK_ASSERT(0 == aclrtMemcpyAsync(env.cbData, cbDataSize, cbData, cbDataSize,
                                        ACL_MEMCPY_HOST_TO_DEVICE, env.aicStream));
        env.cbDataCopied = true;
    }

    return 0;
}

int mega_init_ctx(DevEnv &env, OpHandle oh[], size_t opLen, uint32_t blockDim, const std::string &cb, void* cbData,
                  size_t cbDataSize, aclrtStream aicpuStream, bool refreshCtx, uint64_t graphId)
{
    int ret;
    const auto &profile = runtimeProfileOptions();
    uint32_t profileFlags = profile.enabled ? MEGA_PROFILE_HOST_EXPORT : 0;
    if (profile.enabled && profile.filterLevel > 0) profileFlags |= MEGA_PROFILE_AICPU;
    if (profile.enabled && profile.aicore) profileFlags |= MEGA_PROFILE_AICORE;
    const int32_t profileFilterLevel = profile.filterLevel;
    if (env.profileFlags != profileFlags || env.profileFilterLevel != profileFilterLevel) {
        env.profileFlags = profileFlags;
        env.profileFilterLevel = profileFilterLevel;
        env.ctxCopied = false;
        for (auto &entry : env.graphContexts) {
            entry.second.ctxCopied = false;
        }
        refreshCtx = true;
        mk_info("MegaKernel profiling: aicpu=%s aicore=%s filter_level=%d\n",
                (profileFlags & MEGA_PROFILE_AICPU) ? "ON" : "OFF",
                (profileFlags & MEGA_PROFILE_AICORE) ? "ON" : "OFF", profileFilterLevel);
    }
    if ((profileFlags & MEGA_PROFILE_AICORE) && env.aicProfSts == nullptr) {
        MK_ASSERT(0 == aclrtMalloc(&env.aicProfSts,
            std::max(env.aicDim + env.aivDim, 2 * env.aivDim) * sizeof(Metrics), ACL_MEM_MALLOC_HUGE_FIRST));
    }
    const std::string cbSoName = cb + std::to_string(env.devId);
    dump_core_info(env, blockDim);
    if (refreshCtx) {
        HOST_PROF_BEGIN_L(mega_init_ctx_refreshCtx, 2)
        env.cbDataCopied = false;
        env.scoreboardPreCleared = false;
        env.ctxCopied = false;
        HOST_PROF_END_L(mega_init_ctx_refreshCtx, 2)
    }
    HOST_PROF_BEGIN_L(mega_init_ctx_setup_cb_data, 2)
    ret = setup_cb_data(env, cbData, cbDataSize);
    if (ret != 0) {
        return ret;
    }
    HOST_PROF_END_L(mega_init_ctx_setup_cb_data, 2)
    HOST_PROF_BEGIN_L(mega_init_ctx_setup_or_update_ctx, 2)
    ret = setup_or_update_ctx(env, oh, opLen, blockDim, cbSoName, refreshCtx);
    if (ret != 0) {
        return ret;
    }
    HOST_PROF_END_L(mega_init_ctx_setup_or_update_ctx, 2)
    if (profileFlags & MEGA_PROFILE_AICORE) {
        size_t clearSize = std::max(env.aicDim + env.aivDim, 2 * env.aivDim) * sizeof(Metrics);
        MK_ASSERT(0 == aclrtMemsetAsync(env.aicProfSts, clearSize, 0, clearSize, env.aicStream));
    }
    MK_ASSERT(0 == aclrtMemsetAsync(env.condRegion, MEGA_COND_REGION_SIZE, 0, MEGA_COND_REGION_SIZE, env.aicStream));
    HOST_PROF_BEGIN_L(mega_init_ctx_load_and_launch_callback, 2)
    MK_ASSERT(0 == aclrtRecordEvent(env.ev, env.aicStream));
    if (env.cbMap.find(cb) == env.cbMap.end()) {
        ret = load_and_launch_callback(env, cb, cbSoName, aicpuStream);
        if (ret != 0) {
            return ret;
        }
    }
    HOST_PROF_END_L(mega_init_ctx_load_and_launch_callback, 2)
    return 0;
}

int launch_kernels_and_finish(DevEnv &env, int32_t devId, uint32_t blockDim,
                              uint32_t aicpuBlockDim, aclrtStream aicpuStream,
                              void *cbData, uint32_t flags, uint64_t graphId)
{
    HOST_PROF_BEGIN_L(mega_launch_aicore, 1)
    int ret;

    if (aicpuBlockDim == 0 || aicpuBlockDim > MAX_CPU_DIM) {
        mk_err("launch_kernels_and_finish: invalid aicpuBlockDim=%u (max=%u)\n",
               aicpuBlockDim, static_cast<uint32_t>(MAX_CPU_DIM));
        return ACL_ERROR_INVALID_PARAM;
    }
    if ((ret = mega_launch_aicore(env, blockDim))) {
        mk_err("mega launch aicore error\n");
        return ret;
    }
    HOST_PROF_END_L(mega_launch_aicore, 1)
    HOST_PROF_BEGIN_L(mega_launch_aicpu, 1)
    // launch aicpu; quarantine device if AICore has already been launched
    if ((ret = mega_launch_aicpu(env, aicpuBlockDim, aicpuStream, cbData, flags, graphId))) {
        env.faulted = true;
        mk_err("mega launch aicpu error (ret=%d); quarantining device %d because aicore was already launched\n", ret, devId);
        return ret;
    }
    HOST_PROF_END_L(mega_launch_aicpu, 1)
    HOST_PROF_BEGIN_L(mega_launch_post_event_sync, 1)
#ifdef ENABLE_TENSOR_DUMP
    // wait for aicore and aicpu to finish and validate exit status so a timed-out
    // kernel marks DevEnv as faulted before any storage can be freed or reused.
    int aicSyncRet = aclrtSynchronizeStream(g_devEnv[devId].aicStream);
    int aicpuSyncRet = aclrtSynchronizeStream(aicpuStream);
    if (aicSyncRet != 0 || aicpuSyncRet != 0) {
        env.faulted = true;
        mk_err("launch_kernels_and_finish: stream sync failed (aic=%d, aicpu=%d); quarantining device %d\n",
               aicSyncRet, aicpuSyncRet, devId);
        return (aicSyncRet != 0) ? aicSyncRet : aicpuSyncRet;
    }
#else
    auto checkEv = [&](int rc, const char *what) -> int {
        if (rc != 0) {
            env.faulted = true;
            mk_err("launch_kernels_and_finish: %s failed (rc=%d); quarantining device %d\n", what, rc, devId);
        }
        return rc;
    };
    if ((ret = checkEv(aclrtRecordEvent(env.ev, aicpuStream), "aclrtRecordEvent(aicpu)"))) return ret;
    if ((ret = checkEv(aclrtStreamWaitEvent(g_devEnv[devId].aicStream, env.ev), "aclrtStreamWaitEvent(aic)"))) return ret;
    if ((ret = checkEv(aclrtRecordEvent(env.doneEv, g_devEnv[devId].aicStream), "aclrtRecordEvent(aic)"))) return ret;
    if ((ret = checkEv(aclrtStreamWaitEvent(aicpuStream, env.doneEv), "aclrtStreamWaitEvent(aicpu)"))) return ret;
#endif
    HOST_PROF_END_L(mega_launch_post_event_sync, 1)
    mk_info("aclrtLaunchMega OK\n");
    return 0;
}

namespace {

struct StaticRuntimeState {
    DevEnv kernels; // Reuse the existing per-device operator address cache.
    mk::StaticSchedule schedule;
    std::vector<OpHandle> ops;
    std::vector<uint8_t> syncBlob;
    std::vector<void *> allocations;
    void *entry = nullptr;
    void *context = nullptr;
    void *sync = nullptr;
    void *counters = nullptr;
    void *initialCounters = nullptr;
    size_t counterBytes = 0;
    void *handle = nullptr;
    aclrtEvent done = nullptr;
    bool launched = false;
    uint32_t profileFlags = 0;
    void *profileMetrics = nullptr;
    size_t profileBytes = 0;
    uint64_t revision = 0;
    StaticSyncProfileStats syncStats;
    std::vector<uint8_t> profileSyncBlob;
    mk::StaticCounterLayout profileCounterLayout;
};

using mk::detail::StaticProfileMode;

using StaticKey = std::pair<aclrtContext, uint64_t>;
// As with g_devEnv, device allocations outlive individual calls. Session/explicit
// release frees them before ACL teardown; process exit reclaims unreleased state.
std::map<StaticKey, StaticRuntimeState> staticStates;

int releaseStaticState(StaticRuntimeState &state)
{
    if (state.launched) {
        int ret = aclrtSynchronizeEvent(state.done);
        if (ret) {
            return ret;
        }
    }
    if (state.handle) {
        int ret = rtDevBinaryUnRegister(state.handle);
        if (ret) {
            return ret;
        }
        state.handle = nullptr;
    }
    for (void *ptr : state.allocations) {
        aclrtFree(ptr);
    }
    if (state.done) {
        aclrtDestroyEvent(state.done);
    }
    state.allocations.clear();
    state.done = nullptr;
    state.launched = false;
    return 0;
}

bool sameStaticOps(const std::vector<OpHandle> &saved, const OpHandle *ops, size_t count)
{
    if (saved.size() != count) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        const auto &a = saved[i];
        const auto &b = ops[i];
        if (a.kernel_type != b.kernel_type || a.tilingDataSize != b.tilingDataSize ||
            strcmp(a.kernelName, b.kernelName) || strcmp(a.objectPath, b.objectPath) ||
            memcmp(a.io, b.io, sizeof(a.io)) ||
            (a.tilingDataSize && memcmp(a.tilingData, b.tilingData, a.tilingDataSize))) {
            return false;
        }
    }
    return true;
}

void requireStaticSuccess(int result)
{
    if (result) {
        throw result;
    }
}

#ifndef ENABLE_PLATFORM_A5
void validateStaticCounterInfo(const mk::HostCounterSyncInfo &info,
    const mk::CbCtxBase &sync, size_t counterBytes)
{
    const size_t depBegin = 2 * counterBytes;
    const size_t depBytes = sync.edgeCount * sizeof(uint32_t);
    if (info.depListOffset < depBegin || info.depListOffset - depBegin > depBytes ||
        info.depCount * sizeof(uint32_t) > depBytes - (info.depListOffset - depBegin)) {
        throw std::invalid_argument("Invalid static notification range");
    }
    for (uint16_t i = 0; i < info.myCount; ++i) {
        if (info.myCounter[i] % COUNTER_INTERVAL || info.myCounter[i] >= counterBytes) {
            throw std::invalid_argument("Invalid static dependency counter");
        }
    }
    const auto *deps = reinterpret_cast<const uint32_t *>(
        reinterpret_cast<const uint8_t *>(sync.counters) + info.depListOffset);
    for (uint16_t i = 0; i < info.depCount; ++i) {
        if (deps[i] % COUNTER_INTERVAL || deps[i] >= counterBytes) {
            throw std::invalid_argument("Invalid static notification counter");
        }
    }
}
#endif

// Owns the temporary host images while preparing one static runtime revision.
// Device allocations stay in state so releaseStaticState also handles partial failure.
class StaticStateBuilder {
public:
    StaticStateBuilder(StaticRuntimeState &state, OpHandle *ops, size_t count,
        const mk::StaticSchedule &schedule)
        : state_(state), ops_(ops), count_(count), schedule_(schedule)
    {
    }

    StaticStateBuilder(const StaticStateBuilder &) = delete;
    StaticStateBuilder &operator=(const StaticStateBuilder &) = delete;

    ~StaticStateBuilder()
    {
        if (hostCtx_) {
            aclrtFreeHost(hostCtx_);
        }
    }

    void prepare(const void *syncContextData, size_t syncContextBytes)
    {
        readSynchronization(syncContextData, syncContextBytes);
        validateSchedule();
        optimizeSynchronization();
        queryGeometry();
        prepareCounters(syncContextBytes);
        prepareContext();
        buildTasks();
        uploadQueue();
    }

private:
    void *allocate(size_t size)
    {
        void *ptr = nullptr;
        requireStaticSuccess(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_HUGE_FIRST));
        state_.allocations.push_back(ptr);
        return ptr;
    }

    void *upload(const void *src, size_t size)
    {
        void *ptr = allocate(size);
        requireStaticSuccess(aclrtMemcpy(ptr, size, src, size, ACL_MEMCPY_HOST_TO_DEVICE));
        return ptr;
    }

    void readSynchronization(const void *syncContextData, size_t syncContextBytes)
    {
        state_.syncBlob.assign(static_cast<const uint8_t *>(syncContextData),
            static_cast<const uint8_t *>(syncContextData) + syncContextBytes);
        // Check header counts before rebinding pointers into the serialized context.
        uint32_t header[5];
        requireStaticSuccess(memcpy_s(header, sizeof(header), state_.syncBlob.data() + 16, sizeof(header)));
        sync_.opTypeStride = header[0];
        sync_.opCount = header[1];
        sync_.edgeCount = header[2];
        sync_.totalTileCount = header[3];
        sync_.readyTileCount = header[4];
        // serializedSize includes op names only when this presence flag is set.
        sync_.opTypesData = reinterpret_cast<const char *>(syncContextData);
        if (sync_.opCount != count_ || sync_.totalTileCount > UINT32_MAX / (2 * COUNTER_INTERVAL) ||
            sync_.readyTileCount > sync_.totalTileCount || sync_.serializedSize() != syncContextBytes) {
            throw std::invalid_argument("Invalid static synchronization context");
        }
        sync_.deserialize(state_.syncBlob.data());
        state_.ops.assign(ops_, ops_ + count_);
    }

    void validateSchedule()
    {
        const auto expected = mk::buildStaticSchedule(sync_, state_.ops,
            schedule_.blockDim, schedule_.vectorsPerGroup, schedule_.tileCosts, schedule_.policy);
        if (expected.offsets != schedule_.offsets || expected.tiles != schedule_.tiles) {
            throw std::invalid_argument("Static schedule does not match the graph");
        }
        state_.schedule = schedule_;
    }

    void optimizeSynchronization()
    {
        // Preserve the original serialized context for revision=0 comparisons; rewrite only this image.
        coalesced_ = state_.syncBlob;
        sync_.deserialize(coalesced_.data());
        const auto notifications = mk::coalesceStaticNotifications(sync_, schedule_);
        const auto counters = mk::coalesceStaticCounters(sync_, schedule_);
        const auto waits = mk::coalesceStaticWaits(sync_, schedule_);
        const auto completion = mk::coalesceStaticCompletedDependencies(sync_, schedule_);
        state_.syncStats = {counters.waitChecksBefore,
            counters.waitChecksRemoved + waits.removed + completion.waitChecksRemoved,
            notifications.updates,
            notifications.removed + counters.updatesRemoved + completion.updatesRemoved,
            counters.groupsBefore, counters.groupsAfter, counters.updatesRemoved,
            counters.waitChecksRemoved, waits.removed, completion.waitChecksRemoved,
            completion.updatesRemoved, completion.unreadCounters};
        if (state_.profileFlags & MEGA_PROFILE_AICORE) {
            state_.profileSyncBlob = coalesced_;
        }
    }

    void queryGeometry()
    {
        requireStaticSuccess(aclrtGetDevice(&deviceId_));
        state_.kernels.devId = deviceId_;
        requireStaticSuccess(rtGetDeviceInfo(deviceId_, RT_MODULE_TYPE_AICORE,
            INFO_TYPE_CORE_NUM, &state_.kernels.aicDim));
        requireStaticSuccess(rtGetDeviceInfo(deviceId_, RT_MODULE_TYPE_VECTOR_CORE,
            INFO_TYPE_CORE_NUM, &state_.kernels.aivDim));
        if (schedule_.blockDim > state_.kernels.aicDim ||
            state_.kernels.aivDim != state_.kernels.aicDim * schedule_.vectorsPerGroup) {
            throw std::invalid_argument("Static schedule exceeds resident device geometry");
        }
    }

    void prepareCounters(size_t syncContextBytes)
    {
#ifdef ENABLE_PLATFORM_A5
        // Only the private static instance is remapped; true shared counters stay shared.
        counterLayout_ = mk::buildStaticCounterLayout(sync_, schedule_);
        state_.counterBytes = counterLayout_.counterBytes;
        state_.counters = upload(counterLayout_.bank.data(), counterLayout_.bank.size() * sizeof(uint32_t));
        if (reinterpret_cast<uintptr_t>(state_.counters) % mk::StaticCounterLayout::interval) {
            throw std::invalid_argument("Static counter bank is not cache-line aligned");
        }
        state_.initialCounters = upload(counterLayout_.bank.data(), state_.counterBytes);
        deviceInfos_ = static_cast<CounterSyncInfo *>(upload(counterLayout_.infos.data(),
            counterLayout_.infos.size() * sizeof(mk::HostCounterSyncInfo)));
#else
        state_.sync = upload(coalesced_.data(), syncContextBytes);
        auto deviceSync = [&](const void *ptr) -> uint8_t* {
            return static_cast<uint8_t *>(state_.sync) +
                (static_cast<const uint8_t *>(ptr) - coalesced_.data());
        };
        state_.counters = deviceSync(sync_.counters);
        state_.initialCounters = deviceSync(sync_.countersCopy);
        state_.counterBytes = static_cast<size_t>(sync_.totalTileCount) * COUNTER_INTERVAL;
        deviceInfos_ = reinterpret_cast<CounterSyncInfo *>(deviceSync(sync_.counterSyncInfo));
#endif
    }

    void prepareMetrics(AicCtx *ctx)
    {
        if (state_.profileFlags & (MEGA_PROFILE_AICORE | MEGA_SAMPLE_TILE_COSTS)) {
            state_.profileBytes = state_.profileFlags & MEGA_SAMPLE_TILE_COSTS
                ? schedule_.tiles.size() * sizeof(StaticTileCost)
                : schedule_.blockDim * (1 + schedule_.vectorsPerGroup) * sizeof(Metrics);
            state_.profileMetrics = allocate(state_.profileBytes);
            ctx->profSts = static_cast<Metrics *>(state_.profileMetrics);
        }
    }

    void prepareContext()
    {
        const size_t ioBytes = sizeof(ops_[0].io);
        size_t contextBytes = offsetof(AicCtx, opCtx) + count_ * sizeof(OpCtx) + count_ * ioBytes + 8;
        for (size_t i = 0; i < count_; ++i) {
            contextBytes += ALIGN_UP(ops_[i].tilingDataSize, size_t{8});
        }
        if (contextBytes > MEGA_MAX_AIC_CTX_SIZE) {
            throw std::invalid_argument("Static operator context exceeds runtime capacity");
        }
        requireStaticSuccess(aclrtMallocHost(&hostCtx_, MEGA_MAX_AIC_CTX_SIZE));
        requireStaticSuccess(memset_s(hostCtx_, MEGA_MAX_AIC_CTX_SIZE, 0, MEGA_MAX_AIC_CTX_SIZE));
        auto *ctx = static_cast<AicCtx *>(hostCtx_);
        ctx->blockDim = schedule_.blockDim;
        ctx->aicCnt = state_.kernels.aicDim;
        ctx->aivCnt = state_.kernels.aivDim;
        ctx->devId = deviceId_;
        ctx->opLen = count_;
        ctx->ioCapacity = OpHandle::kIoCapacity;
        ctx->countersBase = static_cast<uint8_t *>(state_.counters);
        ctx->profileFlags = state_.profileFlags;
        prepareMetrics(ctx);
#ifdef ENABLE_PLATFORM_A3
        uint32_t fftsLen = 0;
        requireStaticSuccess(rtGetC2cCtrlAddr(&ctx->fftsAddr, &fftsLen));
#endif
        // A5 uses local MIX flags and the regbase Triton ABI, without FFTS.
        char *io = reinterpret_cast<char *>(&ctx->opCtx[count_]);
        char *args = io + count_ * ioBytes;
        requireStaticSuccess(fill_op_ctx_table(state_.kernels, ops_, count_, ctx, io, args, ioBytes));
        contextBytes_ = args - static_cast<char *>(hostCtx_);
    }

    const mk::HostCounterSyncInfo &counterInfo(uint32_t id) const
    {
#ifdef ENABLE_PLATFORM_A5
        return counterLayout_.infos[id];
#else
        const auto &info = sync_.counterSyncInfo[id];
        validateStaticCounterInfo(info, sync_, state_.counterBytes);
        return info;
#endif
    }

    void buildTasks()
    {
        const auto *ctx = static_cast<AicCtx *>(hostCtx_);
        tasks_.resize(sync_.totalTileCount);
        for (uint32_t id = 0; id < sync_.totalTileCount; ++id) {
            const auto &tile = sync_.tiles[id];
            if (tile.opId == UINT16_MAX) {
                continue;
            }
            const auto &op = ctx->opCtx[tile.opId];
            const auto &info = counterInfo(id);
            auto &task = tasks_[id];
            task.dispatchHeader = packDispatchHeader(tile.opId, tile.tileId, sync_.ops[tile.opId].totalTiles, 0);
            // Static wait/notify is required even with ENABLE_PRE_DISPATCH=OFF.
            task.launchMeta = static_cast<uint32_t>(op.kernel_type) |
                (uint64_t(packSyncMeta(info.myCount, info.depCount, 0, 0, info.inlineSync)) << 32U);
            task.addr = op.addr;
            task.mix_aiv_offset = op.mix_aiv_offset;
            task.args_offset = op.args_offset;
            task.tiling_offset = op.tiling_offset;
            task.dependInfo = deviceInfos_ + id;
        }
#ifdef ENABLE_PLATFORM_A5
        if (state_.profileFlags & MEGA_PROFILE_AICORE) {
            state_.profileCounterLayout = std::move(counterLayout_);
        }
#endif
    }

    void uploadQueue()
    {
        // Host IDs remain global; device offsets index lane-contiguous descriptors.
        // MIX copies share dependInfo/counters, preserving the original group semantics.
        std::vector<TaskEle> queuedTasks;
        queuedTasks.reserve(schedule_.tiles.size());
        for (uint32_t id : schedule_.tiles) {
            queuedTasks.push_back(tasks_[id]);
        }
        StaticAicCtx fixed{};
        state_.context = upload(hostCtx_, contextBytes_);
        aclrtFreeHost(hostCtx_);
        hostCtx_ = nullptr;
        fixed.tasks = static_cast<TaskEle *>(upload(queuedTasks.data(), queuedTasks.size() * sizeof(TaskEle)));
        fixed.offsets = static_cast<uint32_t *>(upload(schedule_.offsets.data(),
            schedule_.offsets.size() * sizeof(uint32_t)));
        state_.entry = upload(&fixed, sizeof(fixed));
        rtDevBinary_t binary{.magic = RT_DEV_BINARY_MAGIC_ELF, .version = 0,
            .data = _binary_static_kernel_o_start,
            .length = static_cast<uint64_t>(_binary_static_kernel_o_end - _binary_static_kernel_o_start)};
        requireStaticSuccess(rtRegisterAllKernel(&binary, &state_.handle));
        requireStaticSuccess(aclrtCreateEventExWithFlag(&state_.done, ACL_EVENT_SYNC));
    }

    StaticRuntimeState &state_;
    OpHandle *ops_;
    size_t count_;
    const mk::StaticSchedule &schedule_;
    mk::CbCtxBase sync_{};
    std::vector<uint8_t> coalesced_;
    mk::StaticCounterLayout counterLayout_;
    std::vector<TaskEle> tasks_;
    CounterSyncInfo *deviceInfos_{nullptr};
    void *hostCtx_{nullptr};
    size_t contextBytes_{0};
    int32_t deviceId_{0};
};

int prepareStaticState(StaticRuntimeState &state, OpHandle *ops, size_t count,
    const mk::StaticSchedule &schedule, const void *syncContextData, size_t syncContextBytes)
{
    try {
        StaticStateBuilder(state, ops, count, schedule).prepare(syncContextData, syncContextBytes);
        return 0;
    } catch (int ret) {
        releaseStaticState(state);
        return ret;
    } catch (const std::exception &error) {
        releaseStaticState(state);
        mk_err("Static prepare: %s\n", error.what());
        return ACL_ERROR_INVALID_PARAM;
    }
}

bool validStaticLaunchInputs(const OpHandle *ops, size_t count,
    aclrtStream stream, const void *syncContextData, size_t syncContextBytes)
{
    return syncContextData && syncContextBytes >= 36 && stream && (!count || ops) && count < UINT16_MAX;
}

uint32_t staticProfileFlags(StaticProfileMode mode)
{
    const auto &profile = runtimeProfileOptions();
    if (mode == StaticProfileMode::TileCosts) {
        return MEGA_SAMPLE_TILE_COSTS;
    }
    if (mode == StaticProfileMode::Environment && profile.enabled && profile.aicore) {
        return MEGA_PROFILE_AICORE;
    }
    return 0;
}

bool sameStaticGraph(const StaticRuntimeState &state, OpHandle *ops, size_t count,
    const mk::StaticSchedule &schedule, const void *syncContextData, size_t syncContextBytes)
{
    return sameStaticOps(state.ops, ops, count) && state.syncBlob.size() == syncContextBytes &&
        memcmp(state.syncBlob.data(), syncContextData, syncContextBytes) == 0 &&
        state.schedule.blockDim == schedule.blockDim &&
        state.schedule.vectorsPerGroup == schedule.vectorsPerGroup &&
        state.schedule.offsets == schedule.offsets && state.schedule.tiles == schedule.tiles;
}

int prepareStaticRevision(StaticRuntimeState &state, OpHandle *ops, size_t count,
    const mk::StaticSchedule &schedule, const void *syncContextData, size_t syncContextBytes,
    uint64_t revision, uint32_t profileFlags)
{
    auto kernels = std::move(state.kernels);
    state = StaticRuntimeState{};
    state.kernels = std::move(kernels);
    state.profileFlags = profileFlags;
    state.revision = revision;
    return prepareStaticState(state, ops, count, schedule, syncContextData, syncContextBytes);
}

int enqueueStaticLaunch(StaticRuntimeState &state, const mk::StaticSchedule &schedule, aclrtStream stream)
{
    int ret = 0;
    // Serialize reuse on device; warm launches do not block on the host.
    if (state.launched && (ret = aclrtStreamWaitEvent(stream, state.done))) {
        return ret;
    }
    if (state.profileMetrics) {
        const size_t metricBytes = state.profileBytes;
        if ((ret = aclrtMemsetAsync(state.profileMetrics, metricBytes, 0, metricBytes, stream))) {
            return ret;
        }
    }
    if ((ret = aclrtMemcpyAsync(state.counters, state.counterBytes, state.initialCounters,
        state.counterBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream))) {
        return ret;
    }
    rtArgsEx_t args{};
    void *kernelArgs[] = {state.context, state.entry};
    args.args = kernelArgs;
    args.argsSize = sizeof(kernelArgs);
    if ((ret = rtKernelLaunchWithHandleV2(state.handle, 0, schedule.blockDim, &args,
        nullptr, reinterpret_cast<rtStream_t>(stream), nullptr))) {
        return ret;
    }
    ret = aclrtRecordEvent(state.done, stream);
    if (ret) {
        // Finish the launch before a record failure permits cached resources to be freed.
        aclrtSynchronizeStream(stream);
        return ret;
    }
    state.launched = true;
    return 0;
}

int exportStaticLaunchProfile(StaticRuntimeState &state, const mk::StaticSchedule &schedule,
    std::vector<double> *costs, uint64_t graphId)
{
    if (!state.profileMetrics) {
        return 0;
    }
    int ret = aclrtSynchronizeEvent(state.done);
    if (ret) {
        return ret;
    }
    if (costs) {
        mk::CbCtxBase sync{};
        sync.deserialize(state.syncBlob.data());
        return collectStaticTileCosts(state.profileMetrics, sync, schedule, *costs);
    }
    int32_t deviceId = 0;
    if ((ret = aclrtGetDevice(&deviceId))) {
        return ret;
    }
    if (state.profileSyncBlob.empty()) {
        return ACL_ERROR_INVALID_PARAM;
    }
    mk::CbCtxBase before{};
    mk::CbCtxBase after{};
    before.deserialize(state.syncBlob.data());
    after.deserialize(state.profileSyncBlob.data());
    const StaticSyncProfileGraph graph{before, after, schedule,
        state.profileCounterLayout.counterBytes ? &state.profileCounterLayout : nullptr};
    return dumpProfile(state.profileMetrics, schedule.blockDim * (1 + schedule.vectorsPerGroup),
        schedule.blockDim, state.ops.data(), state.ops.size(), graphId, deviceId, "static",
        nullptr, nullptr, 0, &state.syncStats, &graph);
}

} // namespace

int aclrtLaunchMegaStatic(OpHandle ops[], size_t count, const mk::StaticSchedule &schedule,
    aclrtStream stream, const void *syncContextData, size_t syncContextBytes, uint64_t graphId, bool refreshCtx)
{
    return mk::detail::launchStatic(ops, count, schedule, stream,
        syncContextData, syncContextBytes, graphId, refreshCtx);
}

int mk::detail::launchStatic(OpHandle ops[], size_t count, const StaticSchedule &schedule,
    aclrtStream stream, const void *syncContextData, size_t syncContextBytes, uint64_t graphId, bool refreshCtx,
    const StaticLaunchOptions &options)
{
#if !defined(ENABLE_PLATFORM_A3) && !defined(ENABLE_PLATFORM_A5)
    mk_err("Static scheduling requires an A3 or A5 runtime build\n");
    return ACL_ERROR_INVALID_PARAM;
#else
    HOST_PROF_INIT(HOST_PROF_DEFAULT_MAX_EVENTS, graphId);
    HOST_PROF_BEGIN_L(aclrtLaunchMegaStatic, 0)
    if (!validStaticLaunchInputs(ops, count, stream, syncContextData, syncContextBytes)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (!count) {
        return schedule.tiles.empty() ? 0 : ACL_ERROR_INVALID_PARAM;
    }
    aclrtContext context = nullptr;
    int ret = aclrtGetCurrentContext(&context);
    if (ret) {
        return ret;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    const StaticKey key{context, graphId};
    auto &state = staticStates[key];
    const uint32_t profileFlags = staticProfileFlags(options.profileMode);
    const bool changed = refreshCtx || graphId == 0 || !state.entry ||
        state.revision != options.revision || state.profileFlags != profileFlags ||
        (options.revision == 0 && !sameStaticGraph(state, ops, count, schedule, syncContextData, syncContextBytes));
    if (changed) {
        if ((ret = releaseStaticState(state))) {
            return ret;
        }
        if ((ret = prepareStaticRevision(state, ops, count, schedule,
            syncContextData, syncContextBytes, options.revision, profileFlags))) {
            staticStates.erase(key);
            return ret;
        }
    }
    if ((ret = enqueueStaticLaunch(state, schedule, stream))) {
        return ret;
    }
    HOST_PROF_END_L(aclrtLaunchMegaStatic, 0)
    return exportStaticLaunchProfile(state, schedule, options.costs, graphId);
#endif
}

int mk::detail::releaseStatic(uint64_t graphId)
{
    aclrtContext context = nullptr;
    int ret = aclrtGetCurrentContext(&context);
    if (ret) {
        return ret;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = staticStates.find({context, graphId});
    if (it == staticStates.end()) {
        return 0;
    }
    if ((ret = releaseStaticState(it->second))) {
        return ret;
    }
    staticStates.erase(it);
    return 0;
}

int aclrtLaunchMega(OpHandle oh[], size_t opLen,
                    uint32_t blockDim, uint32_t aicpuBlockDim,
                    aclrtStream aicpuStream, const std::string &cb, void *cbData,
                    size_t cbDataSize, uint32_t flags, bool refreshCtx)
{
    // No graph identity is available through the legacy ABI. Passing zero
    // makes the identity-aware path conservatively refresh every launch.
    return aclrtLaunchMegaWithGraphId(oh, opLen, blockDim, aicpuBlockDim,
                                      aicpuStream, cb, cbData, cbDataSize,
                                      flags, refreshCtx, 0);
}

namespace {

int waitForDynamicInputs(const DevEnv &env, aclrtStream callerStream)
{
    // Dynamic graphs can follow native caller-stream producers too. MK must not
    // occupy their cores while waiting for AICPU; ev/doneEv carry the reverse edge.
    if (callerStream != env.aicStream) {
        int ret = aclrtRecordEvent(env.inputReadyEv, callerStream);
        if (ret) {
            return ret;
        }
        ret = aclrtStreamWaitEvent(env.aicStream, env.inputReadyEv);
        if (ret) {
            return ret;
        }
    }
    return 0;
}

int exportDynamicLaunchProfile(DevEnv &env, uint32_t deviceId, uint32_t blockDim,
    uint32_t cpuDim, const OpHandle *ops, size_t opCount, uint64_t graphId)
{
    if (!(env.profileFlags & MEGA_PROFILE_HOST_EXPORT)) {
        return 0;
    }
    int ret = aclrtSynchronizeStream(env.aicStream);
    if (ret) {
        env.faulted = true;
        mk_err("exportDynamicLaunchProfile: aclrtSynchronizeStream failed (ret=%d); quarantining device %u\n",
               ret, deviceId);
        return ret;
    }
    return dumpProfile((env.profileFlags & MEGA_PROFILE_AICORE) ? env.aicProfSts : nullptr,
        blockDim * (1 + env.aivDim / env.aicDim), blockDim, ops, opCount,
        graphId, deviceId, "dynamic", env.aicpuProfileEvents, env.aicpuProfileCounts,
        (env.profileFlags & MEGA_PROFILE_AICPU) ? cpuDim : 0);
}

int getDynamicDevice(int32_t &devId)
{
    int ret = 0;
    HOST_PROF_BEGIN_L(aclrtGetDevice, 1)
    if ((ret = aclrtGetDevice(&devId))) {
        mk_err("mega get devID wrong\n");
        return ret;
    }
    HOST_PROF_END_L(aclrtGetDevice, 1)
    return 0;
}

int initializeDynamicDevice(int32_t devId)
{
    int ret = 0;
    HOST_PROF_BEGIN_L(mega_init_device, 1)
    // init device
    if ((ret = mega_init_device(devId))) {
        mk_err("mega init device wrong\n");
        return ret;
    }
    HOST_PROF_END_L(mega_init_device, 1)
    return 0;
}

} // namespace

int aclrtLaunchMegaWithGraphId(OpHandle oh[], size_t opLen,
    uint32_t blockDim, uint32_t aicpuBlockDim, aclrtStream aicpuStream, const std::string &cb,
    void *cbData, size_t cbDataSize, uint32_t flags, bool refreshCtx, uint64_t graphId)
{
    HOST_PROF_INIT(HOST_PROF_DEFAULT_MAX_EVENTS, graphId);
    HOST_PROF_BEGIN_L(aclrtLaunchMega, 0)
    int ret;
    int32_t devId;
    if ((ret = getDynamicDevice(devId))) {
        return ret;
    }
    std::unique_lock<std::mutex> lk(g_mutex);
    if ((ret = initializeDynamicDevice(devId))) {
        return ret;
    }
    HOST_PROF_BEGIN_L(mega_init_ctx, 1)
    DevEnv &env = g_devEnv[devId];
    if (env.faulted) {
        mk_err("aclrtLaunchMegaWithGraphId: device %d is quarantined after a previous launch failure\n", devId);
        return -EIO;
    }

    const uint64_t previousGraphId = env.activeGraphId;
    const bool contextCached = env.activeGraphId == graphId ||
                               env.graphContexts.find(graphId) != env.graphContexts.end();
    if ((ret = activate_graph_context(env, graphId))) {
        mk_err("mega activate graph context wrong\n");
        return ret;
    }

    if ((ret = waitForDynamicInputs(env, aicpuStream))) {
        return ret;
    }

    // Topology metadata is graph-local. A cached graph switch reuses its full
    // context and callback data, while setup_or_update_ctx below still updates
    // the IO table with the current external tensor addresses.
    const bool topologyChanged = env.activeOpLen != opLen ||
        env.activeCbDataSize != cbDataSize || env.activeBlockDim != blockDim;
    const bool graphChanged = previousGraphId != graphId;
    const bool effectiveRefreshCtx = refreshCtx || graphId == 0 || (!contextCached) || topologyChanged;
    if (graphChanged || topologyChanged) {
        mk_info("[graph-switch]active=%llx,next=%llx(ops=%zu,cb=%zu,block=%u),context=%d,refresh=%d\n",
            previousGraphId, graphId, opLen, cbDataSize, blockDim, contextCached, effectiveRefreshCtx);
    }

    // init ctx
    if ((ret = mega_init_ctx(env, oh, opLen, blockDim, cb, cbData, cbDataSize,
        aicpuStream, effectiveRefreshCtx, graphId))) {
        mk_err("mega init ctx wrong\n");
        return ret;
    }
    env.activeGraphId = graphId;
    env.activeOpLen = opLen;
    env.activeCbDataSize = cbDataSize;
    env.activeBlockDim = blockDim;
    save_active_graph_context(env);
    HOST_PROF_END_L(mega_init_ctx, 1)
    ret = launch_kernels_and_finish(env, devId, blockDim, aicpuBlockDim, aicpuStream, cbData, flags, graphId);
    if (!ret) {
        ret = exportDynamicLaunchProfile(env, devId, blockDim, aicpuBlockDim, oh, opLen, graphId);
    }
    HOST_PROF_END_L(aclrtLaunchMega, 0)
    return ret;
}

/**
 * launch aicpu agent
 * 下发一个aicpu算子: notfiy/wait
 * data 是传输的数据
 */
int aclrtLaunchMegaTask(aclrtStream aicpuStream, void *data)
{
    int32_t devId = 0;
    int ret = 0;
    if ((ret = aclrtGetDevice(&devId))) {
        mk_err("mega get devID wrong\n");
        return ret;
    }

    DevEnv &env = g_devEnv[devId];
    if (env.faulted) {
        mk_err("aclrtLaunchMegaTask: device %d is quarantined after a previous launch failure\n", devId);
        return -EIO;
    }

    AicpuCtxArgs args{};
    strcpy_s(args.kernelName, sizeof(args.kernelName), "aicpu_mq_agent");
    strcpy_s(args.soName, sizeof(args.soName), "libaicpu_manager.so");
    args.cbData = data;
    args.ctx = static_cast<AicCtx *>(env.aicCtx);
    uint32_t aicpuBlockDim = 1; // 每个req stream只启动一个apicpu_agent
    args.aicpuDim = aicpuBlockDim;
    args.condRegion = env.condRegion;
    rtAicpuArgsEx_t rtArgs;
    memset_s(&rtArgs, sizeof(rtArgs), 0, sizeof(rtArgs));
    rtArgs.args = &args;
    rtArgs.argsSize = sizeof(args);
    rtArgs.kernelNameAddrOffset = offsetof(struct AicpuCtxArgs, kernelName);
    rtArgs.soNameAddrOffset = offsetof(struct AicpuCtxArgs, soName);
    mk_info("start aicpu_mq_agent !\n");
    ret = rtAicpuKernelLaunchExWithArgs(
        rtKernelType_t::KERNEL_TYPE_AICPU_KFC, "PK_AICPU", aicpuBlockDim, &rtArgs, nullptr, reinterpret_cast<rtStream_t>(aicpuStream), 0);
    if (ret) {
        mk_err("%s aicpu launch error\n", __func__);
        return ret;
    }
    mk_info("start aicpu_mq_agent done !\n");
    return 0;
}

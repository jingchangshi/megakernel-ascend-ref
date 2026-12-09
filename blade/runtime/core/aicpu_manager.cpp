#include <stdio.h>
#include <condition_variable>
#include <atomic>
#include <queue>
#include <deque>
#include <vector>
#include <stdint.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>
#include <time.h>
#include <string>
#include <unordered_map>
#include <mutex>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#include <csignal>

#include <sched.h>
#include <pthread.h>
#include <thread>
#include <chrono>
#include <algorithm>
#include <sched.h>

#include "securec.h"

#include "logger.h"
#include "securec.h"
#include "utils.h"
#include "tracer.h"
#include "aicpu_manager.h"
#include "aicpu_prof.h"
#include "aicpu_scheduler_core.h"
#include "mix_core_selection.h"
#include "common/cache_ops.h"
#include <link.h>
#include <elf.h>

uint64_t rdtsc_resolution_hz = 0;
void* g_profile_base = nullptr;
unsigned long int g_cur_event_id[MAX_CPU_DIM * LONG_STRIPE] = {0};
int g_cpu_dim = 0;
bool g_aicore_profile_file_initialized[MAX_CPU_DIM] = {false};
bool g_profile_enabled = false;
int g_profile_filter_level = LOG_LEVEL_0;
thread_local uint64_t g_current_graph_id = 0;
bool aiv = false;
#if MEGAKERNEL_KO_ENABLE
const char *g_ko_filename = "/dev/aic-pt";
#endif
struct alignas(64) bool_aligned64 {
    std::atomic<bool> value{true};
};
bool_aligned64 g_thread_has_ide_aic[MAX_CPU_DIM];
bool_aligned64 g_thread_has_ide_aiv[MAX_CPU_DIM];
bool_aligned64 g_thread_has_ide_mix[MAX_CPU_DIM];
alignas(128) static int8_t g_rings_pool[NUM_RINGS][MAX_BYTE_SIZE] = {0};

#define rmb() asm volatile("dmb ishld" : : : "memory")
#define wmb() asm volatile("dmb ishst" : : : "memory")
#define mb() asm volatile("dmb ish" : : : "memory")
#define cpu_relax() asm volatile("yield" ::: "memory")

#include "ring.h"

class Cleaner {
    static std::mutex lk;
    static std::vector<std::pair<volatile uint32_t*, uint32_t>> reg32Set;

public:
    static void addReg32Set(volatile uint32_t* a, uint32_t v)
    {
        mk_info("addreg32Set %llx - %x", (unsigned long long)a, v);
        std::unique_lock<std::mutex> ul(lk);
        reg32Set.push_back(std::make_pair(a, v));
    }
    static void clean()
    {
        return;  //TODO
        std::unique_lock<std::mutex> ul(lk);
        for (auto x : reg32Set) {
            mk_info("do clear set %llx to %x", (unsigned long long)x.first, x.second);
            *(volatile uint32_t*)x.first = x.second;
        }
        reg32Set.clear();
        ul.unlock();
        mb();
    }
    ~Cleaner()
    {
        mk_info("do cleaner");
        clean();
    }
} g_cleaner;

int profile_init(int cpu_dim, bool enabled, int filter_level)
{
    g_profile_enabled = enabled;
    g_profile_filter_level = std::max(0, std::min(filter_level, 5));
    if (!g_profile_enabled) {
        return 0;
    }
    static std::once_flag profileInitFlag;
    static int profileInitResult = 0;
    std::call_once(profileInitFlag, [cpu_dim] {
        if (cpu_dim <= 0 || cpu_dim > MAX_CPU_DIM || rdtsc_init() != 0) {
            profileInitResult = -1;
            return;
        }
        g_profile_base = calloc(static_cast<size_t>(cpu_dim), PROFILE_SPACE);
        if (g_profile_base == nullptr) {
            profileInitResult = -1;
            return;
        }
        g_cpu_dim = cpu_dim;
    });
    if (profileInitResult != 0 || g_cpu_dim != cpu_dim) {
        return -1;
    }
    return 0;
}

void profile_dump(int cpuid)
{
    MK_ASSERT(cpuid < g_cpu_dim);
    char filename[256];
    sprintf_s(filename, sizeof(filename), "/var/log/npu/slog/debug/raw_profile_%d.data", cpuid);

    // Each AICPU thread owns a distinct file. Truncate it for this dump so a
    // new workload can never append events to stale profiling data.
    FILE* fp = fopen(filename, "w");
    if (fp == nullptr)
        return;

    struct trace_event* te = (struct trace_event*)((char*)g_profile_base + PROFILE_SPACE * cpuid);
    const unsigned long int eventCount =
        std::min(g_cur_event_id[cpuid * LONG_STRIPE],
                 static_cast<unsigned long int>(PROFILE_EVENTS_PER_CPU));
    for (unsigned long int i = 0; i < eventCount; ++i) {
        // mk_debug("========= trace_event %c %s %s %d %d %llu %llu", te->phase, te->cat, te->name, te->pid, te->tid, te->ts, te->dur);
        fprintf(fp, "%c %s %s %d %d %llu %llu %llu\n", te->phase, te->cat, te->name, te->pid, te->tid, te->ts, te->dur, static_cast<unsigned long long>(te->graph_id));
        te++;
    }
    fclose(fp);
}

std::mutex Cleaner::lk;
std::vector<std::pair<volatile uint32_t*, uint32_t>> Cleaner::reg32Set;

void sigHandler(int signum)
{
    mk_info("sighandler %d", signum);
    exit(signum);
}

extern "C" __attribute__((constructor)) void preload(int32_t argc, char** argv)
{
    int cpu = sched_getcpu();

    std::string device_log_path = "/var/log/npu/slog/debug/mega_pk_log.log";
    mk_logger_init_with_path(device_log_path.c_str());
    mk_info("\n\n\n");
    mk_info("preload start %s", argv[0]);

    struct sigaction sa;
    sa.sa_handler = sigHandler;
    sigemptyset(&sa.sa_mask);  // 清空屏蔽集
    sa.sa_flags = 0;
}

// from megakernel.h
typedef int (*TileCallback)(void *cbCtx, int opCode, const std::vector<int> &tileIds, int tileCnt, int threadId, int totalThread);
// #define FAST_PATH_OPEN_CLOSE_EACH_TIME

#define REG_AIC_CORE_ADDR_OFFSET (0x400000ULL + 0x400000ULL)
#define REG_AIC_CORE_CUBE_VECTOR_OFFSET 0x100000ULL
#ifdef ENABLE_PLATFORM_A3
#define SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG 0xA0
#define SOC_AIC_SC_REG_COND_SPR_0_REG 0x4C8
#endif

#ifdef ENABLE_PLATFORM_A5
#define SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG 0xD0
#define SOC_AIC_SC_REG_COND_SPR_0_REG 0x5108
#endif // ENABLE_PLATFORM_A5

#define REG_SPR_FAST_PATH_ENABLE 0x18
#define REG_SPR_FAST_PATH_OPEN 0xE
#define REG_SPR_FAST_PATH_CLOSE 0xF
#define PHYSICAL_AICORE_CNT 25
#define PRELOAD_FLAG_SHIFT_BITS 32

std::unordered_map<size_t, TileCallback> g_funcMap;
std::mutex g_lk;
bool g_inited = false;
std::atomic<int32_t> g_devId{-1};

#ifdef ENABLE_PLATFORM_A3
// Legacy device-side profile export selects even device IDs, not AICPU cores.
constexpr int32_t kA3DeviceProfileIdStride = 2;
#endif
void* g_aicRegBase = NULL;

uint64_t g_regs[DAV_3510::MAX_CORE * 3];

#if MEGAKERNEL_KO_ENABLE
int g_ko_fd = -1;
#endif

pthread_barrier_t g_barrier;

// first version queue, TODO: lockfree
struct rte_ring* g_taskQueue;
struct rte_ring* g_taskQueueAiv;
struct rte_ring* g_taskQueueAic;
struct rte_ring* g_taskQueueMix;
typedef size_t aligned_size_t_64;
struct HostRingEntry {
    TaskUnionSlot slot;
    uint16_t mixSlot{mk::sched::kInvalidMixSlot};
    uint8_t mixRole{mk::sched::kInvalidMixRole};
    uint8_t reserved{0};
};
struct AicpuLocal {
    struct CoreInfo {
        uint16_t threadID;
        uint16_t blockID;
        uint16_t coreID;
        uint16_t subBlockID;
        uint16_t globalBlockID;
        void* regBase;
        AicLocal* al;
        // Host-side mirror of al->ring[]. al->ring lives in device HBM (env.aicLocal
        // is aclrtmalloc'd): doLaunch writes a slot then `dc civac` the cacheline, so
        // the next host read in checkComplete is always a device miss (hundreds of ns
        // per completed tile — the dominant cost of the getTileTask scan). hostRing
        // holds the same TaskEle copy in plain host memory; checkComplete reads it
        // instead of al->ring to keep the completion scan in host cache. Indexed
        // identically to al->ring (value & (TASK_RING_SIZE-1)), written in doLaunch
        // right next to *tgt = ele, and never flushed (AICore does not read it).
        // Single-threaded per core: the same thread launches and polls its own
        // [startBID,endBID) cores (see getCIDToLaunch / the work loop), so no
        // synchronization is needed — same access model as the device ring.
        HostRingEntry* hostRing;
        uint64_t ringConsumedIdx;
        uint64_t preNotifyPending;
        uint32_t preLoadFlag, lastDMB;
#ifdef ENABLE_PLATFORM_A3
        uint64_t regHighValue;
        uint32_t regLow4;
        uint32_t regHigh4;
#endif
    };
    struct __attribute__((aligned(64))) ThreadInfo {
        uint8_t dispatchSignal;
        uint32_t startBID, endBID, lastAicBID, lastAivBID;
        uint32_t unUsedAic, unUsedAiv;
        uint32_t runningAic, runningAiv;
        long threadTileLaunchCnt, threadTileFinishCnt;
        uint32_t condSegBaseOff = 0;
        uint32_t condSegSize = 0;
        std::deque<TaskEle> pendingMix;
        std::deque<TaskEle> pendingCube;
        std::deque<TaskEle> pendingVec;
    };
    int32_t cpuDim, blockDim;
    // aivCnt divide by aicCnt
    int32_t vdc;
    mk::sched::LaunchMode launchMode{mk::sched::LaunchMode::Mix};
    mk::sched::LaunchLayout launchLayout{};
    int handshakeStatus{0};
    struct OpCtx* opCtx;
    int32_t* condBase = nullptr;  // cond region 基址, 每核独占 4 字节 int32 槽 (按核索引做指针运算)
    std::vector<CoreInfo> coreInfo;  // 0-blockDim:cube ;blockDim-blockDim*3:vec
    // Flat backing store for every CoreInfo::hostRing (totalHSCnt * TASK_RING_SIZE
    // TaskEle slots). Allocated in handShakeAic alongside coreInfo; each core's
    // hostRing points at its own TASK_RING_SIZE slice. Host-only, never flushed.
    std::vector<HostRingEntry> hostRingSlots;
    std::vector<mk::sched::MixTracker> mixTrackers;
    std::vector<mk::sched::CoreGroupScheduler> groupSchedulers;
    mk::sched::QuitCoordinator quitCoord;
    std::mutex overflowMtx;
    std::deque<TaskEle*> overflowAic;
    std::deque<TaskEle*> overflowAiv;
    std::deque<TaskEle*> overflowMix;
    std::vector<uint16_t> fastCoreInfo_RunningTaskCnt; // increase cache hit rate
    // finishedIdx split out of CoreInfo into a contiguous uint32_t array (mirrors
    // fastCoreInfo_RunningTaskCnt): checkComplete reads/writes it every call, so
    // keeping it dense improves cache density over the large CoreInfo struct.
    // uint32_t 与 cond 区 int32 计数器的 delta 算术匹配 (A5 atomicAdd 单调累加, 实际不绕回)。
    std::vector<uint32_t> fastCoreInfo_FinishedIdx8;
    std::vector<uint32_t> preloadFlags;
    std::vector<ThreadInfo> tInfo;

    std::atomic<long> tileLaunchedCnt __attribute__((aligned(128)));
    std::atomic<long> tileFinishedCnt __attribute__((aligned(128)));

    /* Graph identity for the current launch scope. Set by mega_init_ctx from
     * aclrtLaunchMegaWithGraphId's graphId parameter. Read by DumpTaskProf
     * to stamp every AICore event with the graph that produced it.
     * 0 = legacy/unset; 1 = target; 2 = draft (convention). */
    uint64_t graphId = 0;
} g_lctx;
/*
 * 通路A：AICPU-(mmio r/w)-CHI总线？-(register)-AICore
通路B：AICPU-(HBM r/w)-HBM-(HBM r/w)-AICore

情况1：需要A通路实现fence
    线程1： wA1 wB1
    线程2： rB1 rA1

情况2：需要B通路实现fence
    线程1： wB1 wA1
    线程2： rA1 rB1
实际情况：现在只有通路B实现fence

实现AICPU/AICore同步两种方式：
1. 基于情况2实现
2. 全部基于通路B实现
 */
void* getRegBase(bool isAic, uint16_t cid)
{
#ifdef ENABLE_PLATFORM_A3
    int coreId;
    if (isAic) {
        coreId = cid;
        return (char*)g_aicRegBase + coreId * REG_AIC_CORE_ADDR_OFFSET;
    } else {
        coreId = cid - PHYSICAL_AICORE_CNT;
        return (char*)g_aicRegBase + (coreId / g_lctx.vdc) * REG_AIC_CORE_ADDR_OFFSET +
               (coreId % g_lctx.vdc + 1ULL) * REG_AIC_CORE_CUBE_VECTOR_OFFSET;
    }
#endif
#ifdef ENABLE_PLATFORM_A5
    return (void *)g_regs[cid];
#endif
}

void setReg(uint32_t globalBlockID, uint32_t reg, uint64_t val)
{
    //mk_info("set block %u reg %u to %lu", globalBlockID, reg, val);
    auto& ci = g_lctx.coreInfo[globalBlockID];
    auto d = (volatile uint64_t*)((char*)ci.regBase + reg);
    *d = val;
#if 0
    uint64_t aligned_addr = ALIGN_DOWN((uint64_t)d, 64);
    asm volatile(
            "dc civac, %[ptr]\n\t"  // 清理指定地址的数据缓存
            "dsb ish\n\t"          // 内存屏障：等待清理操作完成
            "isb"                  // 指令屏障：确保后续指令取指正确
            :
            : [ptr] "r" (aligned_addr)
    : "memory"
    );
#endif
}

void setReg32(uint32_t globalBlockID, uint32_t reg, uint32_t val, bool addClean = false, uint32_t cleanVal = 0)
{
    //mk_info("set block %u reg %u to %lu", globalBlockID, reg, val);
    auto& ci = g_lctx.coreInfo[globalBlockID];
    auto d = (volatile uint32_t*)((char*)ci.regBase + reg);
    *d = val;
    if (addClean)
        Cleaner::addReg32Set(d, cleanVal);
}
uint64_t getReg(uint32_t globalBlockID, uint32_t reg)
{
    auto& ci = g_lctx.coreInfo[globalBlockID];
    auto d = (volatile uint64_t*)((char*)ci.regBase + reg);
    return *d;
}
uint64_t getReg32(uint32_t globalBlockID, uint32_t reg)
{
    auto& ci = g_lctx.coreInfo[globalBlockID];
    auto d = (volatile uint32_t*)((char*)ci.regBase + reg);
    return *d;
}

static inline void setRegStnpHigh(AicpuLocal::CoreInfo& ci, uint32_t reg, uint32_t data)
{
#ifdef ENABLE_PLATFORM_A3
    uint64_t val = data;
    volatile uint64_t* addr = reinterpret_cast<volatile uint64_t*>(reinterpret_cast<char*>(ci.regBase) + reg);
    // 只修改old_low高32bit
    uint64_t new_low = ci.regLow4 | (val << 32);
    // 写回 没有问题
    __asm__ volatile(
        "stnp %0, %1, [%2]\n\t"
        :
        : "r" (new_low), "r" (ci.regHighValue), "r" (addr)
        : "memory"
    );
    ci.regHigh4 = data;
#endif
}

static inline void setRegStnpHigh(uint32_t globalBlockID, uint32_t reg, uint32_t data)
{
    setRegStnpHigh(g_lctx.coreInfo[globalBlockID], reg, data);
}

static inline void setRegStnpLow(AicpuLocal::CoreInfo& ci, uint32_t reg, uint32_t data)
{
#ifdef ENABLE_PLATFORM_A3

    uint64_t val = data;
    volatile uint64_t* addr = reinterpret_cast<volatile uint64_t*>(reinterpret_cast<char*>(ci.regBase) + reg);
    uint64_t new_low = (static_cast<uint64_t>(ci.regHigh4) << 32) | val;
    // 写回 该种读写寄存器的方法没有问题
    __asm__ volatile(
        "stnp %0, %1, [%2]\n\t"
        :
        : "r" (new_low), "r" (ci.regHighValue), "r" (addr)
        : "memory"
    );
    ci.regLow4 = data;
#endif
}

static inline void setRegStnpLow(uint32_t globalBlockID, uint32_t reg, uint32_t data)
{
    setRegStnpLow(g_lctx.coreInfo[globalBlockID], reg, data);
}

static inline void setRegStnp(uint32_t globalBlockID, uint32_t reg, uint32_t data)
{
    uint32_t val = data;  // 8位扩展到32位
    auto& ci = g_lctx.coreInfo[globalBlockID];
    auto addr = reinterpret_cast<volatile uint32_t*>(reinterpret_cast<uint8_t*>(ci.regBase) + reg);
    __asm__ volatile(
        "dsb sy\n\t"
        "stnp %w0, %w1, [%2]\n\t"
        "dsb sy\n\t"
        :
        : "r" (val),   // 数据在低4位
          "r" (0),     // 第二个寄存器写0
          "r" (addr)   // 目标地址
        : "memory"
    );
}

static inline uint64_t getDataBaseHighValue(uint32_t globalBlockID, uint32_t reg)
{
    uint64_t old_high;
    uint64_t old_low;
    auto& ci = g_lctx.coreInfo[globalBlockID];
    volatile uint64_t* addr = reinterpret_cast<volatile uint64_t*>(reinterpret_cast<char*>(ci.regBase) + reg);
    /* 读取当前16字节 */
    __asm__ volatile(
        // "dsb sy\n\t"
        "ldnp %0, %1, [%2]"
        : "=r" (old_low), "=r" (old_high)
        : "r" (addr)
        : "memory"
    );

    return old_high;
}

int DumpTaskProf(AicCtx* ctx, int cid, FILE* fp)
{
    if ((ctx->profileFlags & MEGA_PROFILE_AICORE) == 0 || ctx->profSts == nullptr) {
        return 0;
    }
    volatile struct Metrics* metric = &(ctx->profSts)[cid];
    if (metric == nullptr) {
        mk_debug("aicore %d Null metric.\n", cid);
        return 0;
    }

    uint64_t cycles_start = rdtsc();
    while (metric->isMetricStop != 1) {
        if (rdtsc() - cycles_start > PROF_DUMP_TIMEOUT_CYCLES) {
            mk_debug("wait metrics done timeout !!!\n");
            return -1;
        }
    };

    std::string cat = "aic_op";
    if (cid >= g_lctx.blockDim) {
        cat = "aiv_op";
    }
    for (int i = 0; i < metric->taskCount; ++i) {
        volatile TaskStat* stat = &(metric->tasks[i]);
        std::string name = std::to_string(stat->opId) + "_" + std::to_string(stat->tileId);
        fprintf(fp, "%c %s %s %d %d %llu %llu %llu\n", 'X', cat.c_str(), name.c_str(), 5678, cid, stat->execStart,
                stat->execEnd - stat->execStart, static_cast<unsigned long long>(g_lctx.graphId));
    }
    return 0;
}

int DumpAicoreProf(AicCtx* ctx, int tid)
{
    char filename[256];
    sprintf(filename, "/var/log/npu/slog/debug/raw_profile_aicore_%d.data", tid);
    // AICore metric buffers are reset before every forward. Truncate stale
    // data on the first dump in this process, then append each forward once so
    // the final trace retains the original multi-iteration layout without
    // duplicating events from earlier forwards.
    const char *mode = g_aicore_profile_file_initialized[tid] ? "a" : "w";
    FILE* fp = fopen(filename, mode);
    if (fp == nullptr)
        return -1;
    g_aicore_profile_file_initialized[tid] = true;

    auto& ci = g_lctx.tInfo[tid];
    const uint32_t vdc = static_cast<uint32_t>(g_lctx.vdc);
    for (int cid = ci.startBID; cid < ci.endBID; ++cid) {
        if (g_lctx.launchMode != mk::sched::LaunchMode::PureAiv) {
            DumpTaskProf(ctx, cid, fp);
        }
        if (g_lctx.launchMode != mk::sched::LaunchMode::PureCube) {
            for (uint32_t vid = 0; vid < vdc; ++vid) {
                DumpTaskProf(ctx, g_lctx.blockDim + cid * vdc + vid, fp);
            }
        }
    }
    fclose(fp);
    return 0;
}

uint16_t getThreadIDByBlockId(uint16_t blockId, int totalDim, int vdc, int totalThread)
{
    return mk::sched::threadIdForGlobalBlock(
        blockId,
        static_cast<uint32_t>(totalDim),
        static_cast<uint32_t>(vdc),
        static_cast<uint32_t>(totalThread),
        g_lctx.launchMode);
}

void regFastPathClose(AicCtx* ctx)
{
#ifdef ENABLE_PLATFORM_A3
    auto al = ctx->local;
    const int totalCnt = ctx->aivCnt + ctx->aicCnt;
    for (int i = 0; i < totalCnt; i++) {
        auto& x = al[i];
        auto& ci = g_lctx.coreInfo[x.globalBlockID];
        setReg32(ci.globalBlockID, REG_SPR_FAST_PATH_ENABLE, REG_SPR_FAST_PATH_CLOSE);
    }
#endif
}

int handShakeAic(AicCtx* ctx, int totalDim, int totalThread)
{
    const auto& layout = g_lctx.launchLayout;
    const int vdc = g_lctx.vdc;
    const uint32_t hsStart = layout.hsStart;
    const uint32_t hsEnd = layout.hsEnd;
    g_lctx.coreInfo.assign(hsEnd, AicpuLocal::CoreInfo{});
    g_lctx.fastCoreInfo_RunningTaskCnt.assign(hsEnd, 0);
    g_lctx.fastCoreInfo_FinishedIdx8.assign(hsEnd, 0);
    g_lctx.preloadFlags.assign(hsEnd, 0);
    // One host-shadow ring per core mirroring ci.al->ring[TASK_RING_SIZE].
    g_lctx.hostRingSlots.assign(static_cast<size_t>(hsEnd) * TASK_RING_SIZE, HostRingEntry{});

#if MEGAKERNEL_KO_ENABLE
    if (g_ko_fd == -1) {
        g_ko_fd = open(g_ko_filename, O_RDWR);
        MK_ERR_ASSERT(g_ko_fd >= 0, "%d %d", g_ko_fd, errno);
        set_dev_id_arg arg;
        arg.dev_id = g_devId.load();
        MK_ASSERT(0 == ioctl(g_ko_fd, IOCTRL_SET_DEV_ID, &arg));
    }
#endif

    auto al = ctx->local;
    const uint32_t perThreadCnt = (static_cast<uint32_t>(totalDim) + totalThread - 1) / totalThread;
    const uint32_t segCidCnt = perThreadCnt * (1 + vdc);
    const uint32_t segSize = (segCidCnt * 4u + 63u) & ~63u;  // 每核 4 字节, 64B 对齐
    std::vector<uint8_t> handshook(hsEnd, 0);
    uint32_t hsCount = 0;
    const uint32_t expected = layout.expectedParticipants;
    int64_t timeoutMs = 10000;
    if (const char* envMs = std::getenv("MK_HANDSHAKE_TIMEOUT_MS")) {
        const long parsed = std::strtol(envMs, nullptr, 10);
        if (parsed > 0) {
            timeoutMs = parsed;
        }
    }
    const auto hsDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    mk_info("start handshake, mode=%u blockDim=%d hsStart=%u hsEnd=%u expected=%u",
            static_cast<unsigned>(layout.mode), totalDim, hsStart, hsEnd, expected);
    set_aic_id_arg arg;
    while (hsCount < expected) {
        bool progress = false;
        for (uint32_t i = hsStart; i < hsEnd; ++i) {
            if (handshook[i] != 0) {
                continue;
            }
            auto& x = al[i];
            mk::cache::civac_range(&x, 64);
            uint32_t dfxVal;
            if (((dfxVal = __atomic_load_n(&x.dfxSts, __ATOMIC_RELAXED)) & DFX_STS_MASK) == STAGE_START) {
                mk::cache::civac_range(&x, 64);
                const bool isAivCore = (dfxVal & DFX_AIV_FLAG) != 0;
                const bool expectAivSlot = (i >= static_cast<uint32_t>(totalDim));
                if (x.globalBlockID != i || isAivCore != expectAivSlot ||
                    (layout.mode == mk::sched::LaunchMode::PureAiv && !isAivCore) ||
                    (layout.mode == mk::sched::LaunchMode::PureCube && isAivCore)) {
                    mk_err("handShake mismatch: idx=%u gid=%u dfx=%x mode=%u",
                           i, x.globalBlockID, dfxVal, static_cast<unsigned>(layout.mode));
                    return -EINVAL;
                }
                mk_info("NUM %u  handShake %s BID %d CID %d SBID %d GID %d at idx %u", hsCount,
                       isAivCore ? "AIV" : "AIC", (int)x.blockID, (int)x.coreID, (int)x.subBlockID,
                       (int)x.globalBlockID, i);
                auto& ci = g_lctx.coreInfo[i];
                ci.threadID = getThreadIDByBlockId(x.globalBlockID, totalDim, vdc, totalThread);
                // 算该核在 cond region 中的 int32 槽位 (按线程分段), 写入 AicLocal 供 aicore 读取。
                const uint16_t tid = ci.threadID;
                uint32_t inSegOff;  // 段内核索引 (每核占 1 个 int32 槽)
                if (i < static_cast<uint32_t>(totalDim)) {
                    // AIC: 段内前 perThreadCnt 个
                    inSegOff = i - tid * perThreadCnt;
                } else {
                    // AIV: 段内 perThreadCnt 之后, 按 (cid - totalDim - tid*perThreadCnt*vdc)
                    inSegOff = perThreadCnt + (i - static_cast<uint32_t>(totalDim) - tid * perThreadCnt * vdc);
                }
                // condBase 是 int32*, 每槽 4 字节; segSize 为字节偏移 (4 对齐), inSegOff 为核索引。
                x.condAddr = g_lctx.condBase + (tid * (segSize / 4u) + inSegOff);
                ci.blockID = x.blockID;
                ci.coreID = x.coreID & 0xFF;
                ci.subBlockID = x.subBlockID;
                ci.globalBlockID = x.globalBlockID;
                g_lctx.fastCoreInfo_RunningTaskCnt[i] = 0;
                g_lctx.fastCoreInfo_FinishedIdx8[i] = 0;
                ci.ringConsumedIdx = 0;
                ci.preNotifyPending = 0;
                ci.lastDMB = 0;
                ci.preLoadFlag = 0;
#ifdef ENABLE_PLATFORM_A3
                ci.regHigh4 = 0;
                ci.regLow4 = 0;
#endif
#if MEGAKERNEL_KO_ENABLE
                if (dfxVal & DFX_AIC_FLAG) {
                    MK_ASSERT(ci.globalBlockID < totalDim);
                    arg.aic_id = ci.coreID;
                    MK_ASSERT(0 == ioctl(g_ko_fd, IOCTRL_SET_AIC_ID, &arg));
                }
#endif
#ifdef ENABLE_PLATFORM_A5
                if (ci.coreID >= DAV_3510::MAX_CORE * 3U) {
                    mk_err("handShake A5 coreID out of bounds: idx=%u isAiv=%d rawCoreId=0x%x coreID=%u",
                           i, (int)isAivCore, (unsigned)x.coreID, (unsigned)ci.coreID);
                    return -EINVAL;
                }
                const uint32_t inDie = ci.coreID % 54U;
                const bool coreIdIsAiv = (inDie >= 18U);
                if (coreIdIsAiv != isAivCore) {
                    mk_err("handShake A5 coreID/regBase mismatch: idx=%u isAiv=%d rawCoreId=0x%x coreID=%u",
                           i, (int)isAivCore, (unsigned)x.coreID, (unsigned)ci.coreID);
                    return -EINVAL;
                }
#endif
                ci.regBase = getRegBase(!!(dfxVal & DFX_AIC_FLAG), ci.coreID);
#ifdef ENABLE_PLATFORM_A5
                if (ci.regBase == nullptr) {
                    mk_err("handShake A5 coreID/regBase mismatch: idx=%u isAiv=%d rawCoreId=0x%x coreID=%u regBase=%p",
                           i, (int)isAivCore, (unsigned)x.coreID, (unsigned)ci.coreID, ci.regBase);
                    return -EINVAL;
                }
#endif
                ci.al = &al[i];
                ci.hostRing = g_lctx.hostRingSlots.data()
                            + static_cast<size_t>(i) * TASK_RING_SIZE;
#ifdef ENABLE_PLATFORM_A3
                setReg32(ci.globalBlockID, REG_SPR_FAST_PATH_ENABLE, REG_SPR_FAST_PATH_OPEN, true,
                         REG_SPR_FAST_PATH_CLOSE);
#endif
#ifdef ENABLE_PLATFORM_A3
                ci.regHighValue = getDataBaseHighValue(x.globalBlockID, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG);
                setRegStnpLow(ci.globalBlockID, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG, 0);
#elif ENABLE_PLATFORM_A5
                setReg(ci.globalBlockID, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG, 0);
                asm volatile("dsb sy" ::: "memory");
#endif
#if MEGAKERNEL_KO_ENABLE
                setReg32(ci.globalBlockID, REG_SPR_FAST_PATH_ENABLE, REG_SPR_FAST_PATH_CLOSE);
#endif
                mb();
                __atomic_store_n(&x.dfxSts, STAGE_AICPU_HS, __ATOMIC_RELAXED);
                mk::cache::civac_range(&x, 64);
                handshook[i] = 1;
                ++hsCount;
                progress = true;
            }
        }
        if (!progress && hsCount < expected) {
            cpu_relax();
            if (std::chrono::steady_clock::now() > hsDeadline) {
                mk_err("handShakeAic timeout: got %u of %u participants (mode=%u, blockDim=%d)",
                       hsCount, expected, static_cast<unsigned>(layout.mode), totalDim);
                return -ETIMEDOUT;
            }
        }
    }
    mk_info("handshake done");
    return 0;
}

thread_local int curTid = 0;

#if MEGAKERNEL_KO_ENABLE
pthread_once_t g_doOnce = PTHREAD_ONCE_INIT;
void onceRoutine()
{
    int32_t devId = g_devId.load();
    MK_ASSERT(devId != -1);
    {
        // set mmap
#define MB (1UL << 20)
#define MMAP_SIZE 200
        set_dev_id_arg arg;
        arg.dev_id = devId;
        int fd = open(g_ko_filename, O_RDWR);
        MK_ASSERT(fd >= 0);
        MK_ASSERT(0 == ioctl(fd, IOCTRL_SET_DEV_ID, &arg));
        g_aicRegBase = mmap(NULL, MMAP_SIZE * MB, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 1 << 12);
        MK_ASSERT(g_aicRegBase != MAP_FAILED);
        close(fd);
        mk_info("set mmap at %lx", (unsigned long)g_aicRegBase);
    }
}
#endif

int32_t getCIDToLaunch(int tid, uint32_t type)
{
    auto& ti = g_lctx.tInfo[tid];
    // lastBID 区分 AIC/AIV：AIC 用 lastAicBID 索引 [startBID,endBID)，AIV 用 lastAivBID 索引
    // [blockDim+startBID*vdc, blockDim+endBID*vdc)，避免两类核共用一个游标相互覆盖，
    // 导致每次在 AIC/AIV 间切换时另一侧 round-robin 起点被错误回退到 startId。
    uint32_t& lastBID = (type == OP_TYPE_VEC) ? ti.lastAivBID : ti.lastAicBID;
    if (type == OP_TYPE_MIX) {
        const int cid = mk::selectMixCore(g_lctx.fastCoreInfo_RunningTaskCnt.data(),
            g_lctx.blockDim, g_lctx.vdc, ti.startBID, ti.endBID, lastBID);
        if (cid >= 0) {
            lastBID = static_cast<uint32_t>(cid);
        }
        return cid;
    }

    int32_t startId = ti.startBID;
    int32_t endId = ti.endBID;
    // blockDim/vdc 在一次 run 内只初始化一次且不修改，缓存到局部变量避免循环内重复加载
    if (type == OP_TYPE_VEC) {
        const int32_t blockDim = g_lctx.blockDim;
        const int32_t vdc = g_lctx.vdc;
        startId = blockDim + ti.startBID * vdc;
        endId = blockDim + ti.endBID * vdc;
    }

    const int32_t range = endId - startId;

    // Round-robin: 从上次选中的下一个核开始搜索。
    // robinOffset ∈ [1, range]，用一次比较-减法替代 % range（省去整数除法；range==0 时本分支不进入）。
    int32_t robinOffset = 0;
    if (lastBID >= startId && lastBID < endId) {
        robinOffset = lastBID - startId + 1;
        if (robinOffset >= range) {
            robinOffset -= range;
        }
    }

    int32_t currId = startId + robinOffset;
    const auto* fastCnt = g_lctx.fastCoreInfo_RunningTaskCnt.data();
    uint64_t minRunningTaskCnt = fastCnt[currId];

    // i=0 对应的核 (startId + robinOffset) 已作为初始 currId/min 读取，从 i=1 开始扫描
    for (int i = 1; i < range; ++i) {
        // robinOffset < range 且 i < range ⇒ off ∈ [1, 2*range)，至多一次回绕，
        // 等价于 (robinOffset + i) % range 但省去整数除法（AArch64 上除法约 10+ 周期）。
        int32_t off = robinOffset + i;
        if (off >= range) {
            off -= range;
        }
        int32_t id = startId + off;

        if (fastCnt[id] < minRunningTaskCnt) {
            minRunningTaskCnt = fastCnt[id];
            currId = id;
        }

        if (minRunningTaskCnt == 0) {  // 空闲核直接选定
            lastBID = currId;
            return currId;
        }
    }

    lastBID = currId;
    return currId;
}

// Per scheduler, per forward: ranges are disjoint, so no shared atomic mask
// or all-core barrier is necessary. Do not clear on completion: a fast core
// must not receive a second tile while a slower group has received none.
static thread_local std::vector<uint64_t> fullWidthMixUsed;
static thread_local bool fullWidthMixEnabled = false;

static bool isFullWidthMix(const TaskEle &task)
{
    return fullWidthMixEnabled && task.opType == OP_TYPE_MIX &&
           task.tileCnt == g_lctx.blockDim && g_lctx.blockDim <= 64;
}

static int32_t getTaskCIDToLaunch(int tid, const TaskEle &task)
{
    if (!isFullWidthMix(task)) {
        return getCIDToLaunch(tid, task.opType);
    }
    auto &ti = g_lctx.tInfo[tid];
    auto &used = fullWidthMixUsed[task.opId];
    const int cid = mk::selectMixCore(g_lctx.fastCoreInfo_RunningTaskCnt.data(),
        g_lctx.blockDim, g_lctx.vdc, ti.startBID, ti.endBID, ti.lastAicBID, used);
    if (cid >= 0) {
        used |= uint64_t{1} << cid;
        ti.lastAicBID = static_cast<uint32_t>(cid);
    }
    // This scheduler has issued its share. Leave the remaining tiles for the
    // scheduler owning the other core groups, rather than using a second wave.
    return cid;
}

// getCIDBatchToLaunch: getCIDToLaunch 的批量版本，用于"已知总 tile 数"的调度场景。
//
// 一次为 batchCnt 个 tile 计算并输出 CID，逐个填入 outCids：
//   1) 负载均衡——每次都命中当前 (fastCoreInfo_RunningTaskCnt[id] + 本批次已分配数) 最小的核，
//      等价于"连续调用 batchCnt 次 getCIDToLaunch（每次都选当前最空闲核）"的水填充效果，
//      使最大在途负载最小化；同负载时按 round-robin 起点破平。
//   2) 保留 round-robin——robinOffset 初值由 lastBID 推导，方式与 getCIDToLaunch 完全一致；
//      每次命中后游标前进一位，函数返回时 lastBID 落在最后一个命中的核上，
//      下一次（批量或单核）调度从其后继续轮转，与连续调用 getCIDToLaunch 语义等价。
//
// 为什么不能直接循环调用 getCIDToLaunch：单核版只读不写 idle 位图与 runningTaskCnt，
// 真正的计数推进发生在 doLaunch 里。若先批量取 CID 再逐个 doLaunch，中间状态不更新，
// 会重复命中同一核。本函数用本地 idle 位图副本 + localExtra[] 在批次内模拟 doLaunch 的计数推进，
// 解决该问题；实际的 idle 位图与 runningTaskCnt 仍由后续 doLaunch 更新，二者保持一致。
//
// 参数：
//   tid      - 线程 id（同 getCIDToLaunch）
//   type     - OP_TYPE_VEC 选 vec 核区间；OP_TYPE_CUBE / OP_TYPE_MIX 选 cube 核区间
//              （MIX 的 vdc 个 vec 子核由调用方按 vecBase = blockDim + cid*vdc 自行下发，同单核版）
//   batchCnt - 需要分配的 CID 数量，必须 > 0
//   outCids  - 输出缓冲区，调用方保证容量 >= batchCnt
// 返回：实际填充数（== batchCnt）；线程核区间为空 (range<=0) 时返回 0。
//
// 注意：本函数只算 CID 不下发；调用方需保证单核累计在途 tile 数 < TASK_RING_SIZE
// （均衡分配下即 batchCnt/range < TASK_RING_SIZE）。
//
// 用法示例（替代 dequeue 循环里逐个 getCIDToLaunch）：
//   uint32_t cids[DEQUEUE_MAX];
//   int32_t n = getCIDBatchToLaunch(tid, OP_TYPE_CUBE, dequeueRet, cids);
//   for (int32_t j = 0; j < n; ++j) { doLaunch(cids[j], *ele[j]); }
int32_t getCIDBatchToLaunch(int tid, uint32_t type, int32_t batchCnt, uint32_t* outCids)
{
    if (batchCnt <= 0) {
        return 0;
    }
    auto& ti = g_lctx.tInfo[tid];
    // lastBID 游标区分 AIC/AIV，与 getCIDToLaunch 一致，避免两类核共用游标相互覆盖。
    uint32_t& lastBID = (type == OP_TYPE_VEC) ? ti.lastAivBID : ti.lastAicBID;

    // --- 核区间与空闲位图（与 getCIDToLaunch 完全一致）---
    int32_t startId = ti.startBID;
    int32_t endId = ti.endBID;
    if (type == OP_TYPE_VEC) {
        const int32_t blockDim = g_lctx.blockDim;
        const int32_t vdc = g_lctx.vdc;
        startId = blockDim + ti.startBID * vdc;
        endId = blockDim + ti.endBID * vdc;
    }
    const int32_t range = endId - startId;
    if (range <= 0) {
        return 0;
    }

    // 本批次内每核"额外"分配计数（叠加在 fastCoreInfo_RunningTaskCnt 之上），用于批次内水填充。
    // range 受硬件核数约束：cube 侧 <= MAX_CORE(36)；vec 侧 = cubeRange*vdc（实测 vdc<=3）。
    // 256 足以覆盖现网所有配置；若未来核数扩展触发下面 MK_ASSERT，调大该常量即可。
    constexpr int32_t MAX_LOCAL_RANGE = 256;
    MK_ASSERT(range <= MAX_LOCAL_RANGE);
    uint32_t localExtra[MAX_LOCAL_RANGE];
    memset(localExtra, 0, sizeof(uint32_t) * static_cast<size_t>(range));

    const auto* fastCnt = g_lctx.fastCoreInfo_RunningTaskCnt.data();

    // round-robin 起点：与 getCIDToLaunch 同一推导（lastBID 的下一个核，回绕）。
    int32_t robinOffset = 0;
    if (lastBID >= static_cast<uint32_t>(startId) && lastBID < static_cast<uint32_t>(endId)) {
        robinOffset = static_cast<int32_t>(lastBID) - startId + 1;
        if (robinOffset >= range) {
            robinOffset -= range;
        }
    }
    uint32_t newLastBID = lastBID;  // 末尾一次性回写，减少对 tInfo 的访存

    int32_t emitted = 0;
    while (emitted < batchCnt) {
        int32_t currOff = robinOffset;
        uint64_t curMin = static_cast<uint64_t>(fastCnt[startId + currOff]) + localExtra[currOff];
        for (int32_t i = 1; i < range; ++i) {
            int32_t off = robinOffset + i;
            if (off >= range) {
                off -= range;
            }
            const uint64_t c = static_cast<uint64_t>(fastCnt[startId + off]) + localExtra[off];
            if (c < curMin) {
                curMin = c;
                currOff = off;
            }
            // 与单核版一致的早退：理论上空闲核已耗尽时 curMin 不会为 0，保留作不变量守卫。
            if (curMin == 0) {
                break;
            }
        }
        const int32_t cid = startId + currOff;
        localExtra[currOff]++;
        outCids[emitted++] = static_cast<uint32_t>(cid);
        newLastBID = static_cast<uint32_t>(cid);
        robinOffset = currOff + 1;
        if (robinOffset >= range) {
            robinOffset -= range;
        }
    }

    lastBID = newLastBID;
    return emitted;
}

// doLaunch 是下发通路最热函数，仅在本编译单元内调用（未在任何头文件声明、外部 TU 也不引用）。
// 标记 static inline：编译器可将其内联进 testFunc 主调度循环及 lazyEnque* / dispatchTask 路径，
// 从而把 g_lctx.blockDim、coreInfo/tInfo 基址等循环不变量提升出 MIX 的 vdc 次内层调用，
// 并消除 MK_ASSERT(0 == doLaunch(...)) 处对返回值的判断与函数调用开销。
static inline void refreshThreadIdleFlags(int tid)
{
    auto& tInfo = g_lctx.tInfo[tid];
    const auto& sched = g_lctx.groupSchedulers[tid];
    tInfo.unUsedAic = sched.launchableIdleAicCount();
    tInfo.unUsedAiv = sched.launchableIdleAivCount();
    g_thread_has_ide_aic[tid].value.store(tInfo.unUsedAic > 0, std::memory_order_relaxed);
    g_thread_has_ide_aiv[tid].value.store(tInfo.unUsedAiv > 0, std::memory_order_relaxed);
    g_thread_has_ide_mix[tid].value.store(sched.launchableIdleMixCount() > 0, std::memory_order_relaxed);
}

static inline int doLaunch(uint32_t cid, const TaskEle& ele,
                           uint16_t mixSlot = mk::sched::kInvalidMixSlot,
                           uint8_t mixRole = mk::sched::kInvalidMixRole)
{
    // 记录每次 doLaunch 的 CID（含线程号 curTid 与 AIC/AIV 类型），用于核对下发是否按
    // round-robin 进行：同一 tid 下同类核的 cid 序列应大致轮转（空闲优先 + 忙时 round-robin）。
    // mk_debug 仅在 DEBUG_ENABLE (CMAKE_BUILD_TYPE=Debug) 时生效，release 构建整句被预处理删除，
    // 对 doLaunch 这一最热下发函数零开销，不影响性能。
    mk_debug("[rr] doLaunch tid=%d cid=%u type=%s opId=%u tileId=%u tileCnt=%u",
        curTid, cid, (cid < g_lctx.blockDim) ? "AIC" : "AIV",
        static_cast<unsigned int>(ele.opId), static_cast<unsigned int>(ele.tileId),
        static_cast<unsigned int>(ele.tileCnt));
    // PROFILE_BEGIN_L(doLaunch, LOG_LEVEL_0)
    PROFILE_BEGIN_L(writeTask, LOG_LEVEL_2)
    auto& ci = g_lctx.coreInfo[cid];
    if (ci.al == nullptr) {
        mk_info("doLaunch: skip cid=%u (al==NULL, core never handshook)", cid);
        return 0;
    }
    // threadID 与后续计数器在同一 cacheline 内，先取到寄存器避免下面 g_thread_has_ide_* 再次从结构体加载 ci.threadID。
    const uint16_t threadID = ci.threadID;
    g_lctx.fastCoreInfo_RunningTaskCnt[cid]++;

    auto& tInfo = g_lctx.tInfo[threadID];  // ci.threadID
    tInfo.threadTileLaunchCnt++;
    // ci.globalBlockID 与 g_lctx.blockDim 的比较在一次 doLaunch 内结果不变，缓存 isAic 避免重复加载 blockDim
    const bool isAic = (cid < g_lctx.blockDim);

    if (isAic) {
        tInfo.runningAic++;
    } else {
        tInfo.runningAiv++;
    }
    const uint32_t maxInFlight = (ele.opId == QUIT_OPCODE)
        ? static_cast<uint32_t>(TASK_RING_SIZE)
        : mk::sched::kTaskRingUsable;
    MK_ASSERT(ci.lastDMB - ci.ringConsumedIdx < maxInFlight);
    const int idx = ci.lastDMB & (TASK_RING_SIZE - 1);
    TaskEle* const tgt = &ci.al->ring[idx];
    *tgt = ele;
    // Mirror the same TaskEle and private MixTracker identity into host-shadow ring.
    ci.hostRing[idx].slot.dispatchHeader = ele.dispatchHeader;
    ci.hostRing[idx].mixSlot = mixSlot;
    ci.hostRing[idx].mixRole = mixRole;
    mk_debug("dispatchHeader = %llx, dispatchHeader = %llx opId %u, tileId %u tileCnt %u opType %d\n",
        ele.dispatchHeader, ci.hostRing[idx].slot.dispatchHeader, ci.hostRing[idx].slot.eleSlot.opId,
        ci.hostRing[idx].slot.eleSlot.tileId, ci.hostRing[idx].slot.eleSlot.tileCnt, ci.hostRing[idx].slot.eleSlot.opType);
    // ARMv8 requires `dsb sy` after `dc civac` before issuing a Device/MMIO doorbell
    // store to DATA_MAIN_BASE so AICore never observes the doorbell ahead of ring[idx] reaching HBM.
    mk::cache::civac_range(tgt, sizeof(TaskEle));
    PROFILE_END_L(writeTask, LOG_LEVEL_2, curTid)

    PROFILE_BEGIN_L(updateDMB, LOG_LEVEL_2)
#ifdef ENABLE_PLATFORM_A3
    setRegStnpLow(ci, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG, ++ci.lastDMB);
#elif ENABLE_PLATFORM_A5
    setReg(ci.globalBlockID, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG, ++ci.lastDMB);
#endif

    PROFILE_END_L(updateDMB, LOG_LEVEL_2, curTid)
    // PROFILE_END_L(doLaunch, LOG_LEVEL_0, curTid)
    return 0;
}

static inline uint64_t threadGroupMask(uint32_t startBid, uint32_t endBid)
{
    const uint32_t cnt = (endBid > startBid) ? (endBid - startBid) : 0U;
    if (cnt == 0 || startBid >= 64U) {
        return 0ULL;
    }
    if (cnt >= 64U) {
        return (~0ULL) << startBid;
    }
    return (((1ULL << cnt) - 1ULL) << startBid);
}

static inline bool tryLaunchScheduledTask(int tid, const TaskEle& ele,
                                          uint32_t aicQueueLim, uint32_t aivQueueLim,
                                          bool markDrainVictim,
                                          bool* fullWidthSkippedOut = nullptr)
{
    if (fullWidthSkippedOut != nullptr) {
        *fullWidthSkippedOut = false;
    }
    auto& sched = g_lctx.groupSchedulers[tid];
    const auto& ti = g_lctx.tInfo[tid];
    const uint32_t vdc = static_cast<uint32_t>(g_lctx.vdc);
    const uint32_t blockDim = static_cast<uint32_t>(g_lctx.blockDim);
    if (ele.opType == OP_TYPE_VEC) {
        const int32_t cid = sched.tryAcquirePureVec(aivQueueLim);
        if (cid < 0) {
            return false;
        }
        MK_ASSERT(0 == doLaunch(static_cast<uint32_t>(cid), ele));
        refreshThreadIdleFlags(tid);
        return true;
    }
    if (ele.opType == OP_TYPE_MIX) {
        uint64_t excluded = 0ULL;
        const bool fw = isFullWidthMix(ele);
        if (fw) {
            excluded = fullWidthMixUsed[ele.opId];
            const uint64_t myMask = threadGroupMask(ti.startBID, ti.endBID);
            if ((excluded & myMask) == myMask) {
                if (fullWidthSkippedOut != nullptr) {
                    *fullWidthSkippedOut = true;
                }
                return false;
            }
        }
        const int32_t cid = sched.tryAcquireMixGroup(markDrainVictim, excluded);
        if (cid < 0) {
            refreshThreadIdleFlags(tid);
            return false;
        }
        if (fw) {
            fullWidthMixUsed[ele.opId] |= (uint64_t{1} << static_cast<uint32_t>(cid));
        }
        const uint16_t mixSlot = g_lctx.mixTrackers[tid].allocate(
            ele.opId, ele.tileId, ele.tileCnt, static_cast<uint16_t>(cid), vdc);
        MK_ASSERT(0 == doLaunch(static_cast<uint32_t>(cid), ele, mixSlot, 0));
        const uint32_t vecBase = blockDim + static_cast<uint32_t>(cid) * vdc;
        for (uint32_t j = 0; j < vdc; ++j) {
            MK_ASSERT(0 == doLaunch(vecBase + j, ele, mixSlot, static_cast<uint8_t>(j + 1)));
        }
        refreshThreadIdleFlags(tid);
        return true;
    }
    const int32_t cid = sched.tryAcquirePureCube(aicQueueLim);
    if (cid < 0) {
        return false;
    }
    MK_ASSERT(0 == doLaunch(static_cast<uint32_t>(cid), ele));
    refreshThreadIdleFlags(tid);
    return true;
}

struct alignas(64) PooledTaskEle {
    TaskEle ele{};
    int16_t ownerTid{-1};
    PooledTaskEle() = default;
    explicit PooledTaskEle(const TaskEle &e, int16_t tid = -1) : ele(e), ownerTid(tid) {}
};
static_assert(std::is_standard_layout_v<PooledTaskEle>, "PooledTaskEle must be standard layout");
static_assert(offsetof(PooledTaskEle, ele) == 0, "PooledTaskEle::ele must sit at offset 0");

mk::sched::PointerStableTaskPool<PooledTaskEle> g_taskPools[MAX_CPU_DIM];
std::mutex g_tasks_mtx;

static inline TaskEle *allocatePooledTask(int tid, const TaskEle &initial = TaskEle())
{
    PooledTaskEle *slot = g_taskPools[tid].allocate(initial, static_cast<int16_t>(tid));
    return &slot->ele;
}

static inline void releasePooledTask(TaskEle *ele)
{
    if (ele == nullptr) {
        return;
    }
    auto *slot = reinterpret_cast<PooledTaskEle *>(ele);
    const int16_t owner = slot->ownerTid;
    if (owner >= 0 && owner < MAX_CPU_DIM) {
        g_taskPools[owner].release(slot);
    }
}

static inline void enqueueOrOverflow(struct rte_ring *ring,
                                     std::deque<TaskEle*> &overflow,
                                     TaskEle *const *items,
                                     size_t count)
{
    if (count == 0) {
        return;
    }
    uint32_t freeSpace = 0;
    const uint32_t enq = rte_ring_enqueue_burst_elem(
        ring, static_cast<const void*>(items),
        sizeof(uint64_t), static_cast<uint32_t>(count), &freeSpace);
    if (enq < count) {
        std::lock_guard<std::mutex> lk(g_lctx.overflowMtx);
        for (size_t i = enq; i < count; ++i) {
            overflow.push_back(items[i]);
        }
    }
}

#if defined(ENABLE_PLATFORM_A3)
#define LAZY_SIZE_MAX 16
#define LAZY_AIC_ENQUEUE_MIN 10
#define LAZY_AIV_ENQUEUE_MIN 12
#elif defined(ENABLE_PLATFORM_A5)
#define LAZY_SIZE_MAX 64
#define LAZY_AIC_ENQUEUE_MIN 32
#define LAZY_AIV_ENQUEUE_MIN 64
#else
#define LAZY_SIZE_MAX 48
#define LAZY_AIC_ENQUEUE_MIN 24
#define LAZY_AIV_ENQUEUE_MIN 48
#endif

struct __attribute__((aligned(64))) LazyTileInfo {
    std::vector<TaskEle*> indexAic;
    std::vector<TaskEle*> indexAiv;
    std::vector<TaskEle*> indexMix;
    unsigned int mixCnts;
};
std::vector<LazyTileInfo> g_lazyTileInfo;

static inline void drainPendingTasks(int tid, uint32_t aicQueueLim, uint32_t aivQueueLim)
{
    auto& ti = g_lctx.tInfo[tid];
    while (!ti.pendingMix.empty()) {
        bool fwSkipped = false;
        if (!tryLaunchScheduledTask(tid, ti.pendingMix.front(), aicQueueLim, aivQueueLim, true, &fwSkipped)) {
            if (fwSkipped) {
                TaskEle* ptr = allocatePooledTask(tid, ti.pendingMix.front());
                enqueueOrOverflow(g_taskQueueMix, g_lctx.overflowMix, &ptr, 1);
                ti.pendingMix.pop_front();
                continue;
            }
            break;
        }
        ti.pendingMix.pop_front();
    }
    if (ti.pendingMix.empty() && g_lctx.groupSchedulers[tid].hasDrainingGroup()) {
        g_lctx.groupSchedulers[tid].clearDraining();
        refreshThreadIdleFlags(tid);
    }
    while (!ti.pendingCube.empty()) {
        if (!tryLaunchScheduledTask(tid, ti.pendingCube.front(), aicQueueLim, aivQueueLim, false)) {
            break;
        }
        ti.pendingCube.pop_front();
    }
    while (!ti.pendingVec.empty()) {
        if (!tryLaunchScheduledTask(tid, ti.pendingVec.front(), aicQueueLim, aivQueueLim, false)) {
            break;
        }
        ti.pendingVec.pop_front();
    }
}

static void lazyEnqueAivTiles(uint16_t tid)
{
    auto& lazy = g_lazyTileInfo[tid];
    const auto aivCnt = lazy.indexAiv.size();
    g_lctx.tileLaunchedCnt.fetch_add(aivCnt, std::memory_order_relaxed);

    TaskEle* deferred[LAZY_SIZE_MAX * 2];
    size_t deferredCnt = 0;
    std::vector<TaskEle*> deferredOverflow;
    for (size_t i = 0; i < aivCnt; ++i) {
        if (!tryLaunchScheduledTask(tid, *lazy.indexAiv[i], 1U, 1U, false)) {
            if (deferredCnt < (LAZY_SIZE_MAX * 2)) {
                deferred[deferredCnt++] = lazy.indexAiv[i];
            } else {
                deferredOverflow.push_back(lazy.indexAiv[i]);
            }
        } else {
            releasePooledTask(lazy.indexAiv[i]);
        }
    }
    enqueueOrOverflow(g_taskQueueAiv, g_lctx.overflowAiv, deferred, deferredCnt);
    enqueueOrOverflow(g_taskQueueAiv, g_lctx.overflowAiv,
                      deferredOverflow.data(), deferredOverflow.size());

    lazy.indexAiv.clear();
}

static void lazyEnqueAicTiles(uint16_t tid)
{
    auto& lazy = g_lazyTileInfo[tid];
    const auto aicCnt = lazy.indexAic.size();
    g_lctx.tileLaunchedCnt.fetch_add(aicCnt, std::memory_order_relaxed);

    TaskEle* deferred[LAZY_SIZE_MAX * 2];
    size_t deferredCnt = 0;
    std::vector<TaskEle*> deferredOverflow;
    for (size_t i = 0; i < aicCnt; ++i) {
        if (!tryLaunchScheduledTask(tid, *lazy.indexAic[i], 1U, 1U, false)) {
            if (deferredCnt < (LAZY_SIZE_MAX * 2)) {
                deferred[deferredCnt++] = lazy.indexAic[i];
            } else {
                deferredOverflow.push_back(lazy.indexAic[i]);
            }
        } else {
            releasePooledTask(lazy.indexAic[i]);
        }
    }
    enqueueOrOverflow(g_taskQueueAic, g_lctx.overflowAic, deferred, deferredCnt);
    enqueueOrOverflow(g_taskQueueAic, g_lctx.overflowAic,
                      deferredOverflow.data(), deferredOverflow.size());
    lazy.indexAic.clear();
}

static void lazyEnqueMixTiles(uint16_t tid)
{
    auto& lazy = g_lazyTileInfo[tid];
    const uint32_t vdc = static_cast<uint32_t>(g_lctx.vdc);
    const auto mixCnt = lazy.indexMix.size();
    g_lctx.tileLaunchedCnt.fetch_add(mixCnt * (1U + vdc), std::memory_order_relaxed);

    TaskEle* deferred[LAZY_SIZE_MAX * 2];
    size_t deferredCnt = 0;
    std::vector<TaskEle*> deferredOverflow;
    for (size_t i = 0; i < mixCnt; ++i) {
        if (!tryLaunchScheduledTask(tid, *lazy.indexMix[i], 1U, 1U, false)) {
            if (deferredCnt < (LAZY_SIZE_MAX * 2)) {
                deferred[deferredCnt++] = lazy.indexMix[i];
            } else {
                deferredOverflow.push_back(lazy.indexMix[i]);
            }
        } else {
            releasePooledTask(lazy.indexMix[i]);
        }
    }
    enqueueOrOverflow(g_taskQueueMix, g_lctx.overflowMix, deferred, deferredCnt);
    enqueueOrOverflow(g_taskQueueMix, g_lctx.overflowMix,
                      deferredOverflow.data(), deferredOverflow.size());
    lazy.indexMix.clear();
    lazy.mixCnts = 0;
}

static inline void flushAllLazyTiles(uint16_t tid)
{
    if (!g_lazyTileInfo[tid].indexAiv.empty()) {
        lazyEnqueAivTiles(tid);
    }
    if (!g_lazyTileInfo[tid].indexAic.empty()) {
        lazyEnqueAicTiles(tid);
    }
    if (!g_lazyTileInfo[tid].indexMix.empty()) {
        lazyEnqueMixTiles(tid);
    }
}

void handleDispatchedTasks(TileCallback cb) {
    PROFILE_BEGIN_L(handleDispatchedTasks, LOG_LEVEL_3)
    auto &ti = g_lctx.tInfo[curTid];
    // Claim the notification before entering the callback.  Clearing it after
    // the callback can erase a notification for the next dispatch round that
    // arrives while this thread is returning from the previous one.
    if (__atomic_exchange_n(&(ti.dispatchSignal), 0, __ATOMIC_ACQ_REL) == 0) {
        return;
    }
    PROFILE_BEGIN_L(handleDispatchedTasksCB, LOG_LEVEL_2)
    cb(nullptr, -2, {}, 0, curTid, g_lctx.cpuDim);
    PROFILE_END_L(handleDispatchedTasksCB, LOG_LEVEL_2, curTid)
    // The dispatched callback can discover downstream tiles and queue them
    // through lazyTileLaunch().  Flush all per-thread lazy queues just like
    // the normal completion-callback path; otherwise a sub-threshold tail can
    // remain buffered forever with no running task left to trigger a flush.
    flushAllLazyTiles(curTid);
    PROFILE_END_L(handleDispatchedTasks, LOG_LEVEL_3, curTid)
}

void processTaskBatch(TileCallback cb, void* cbCtx, std::tuple<int, int, std::vector<int>>& lastCb,
    int threadID, const TaskEleSlot& task)
{
    auto& lastOpId = std::get<0>(lastCb);
    auto& lastTileCnt = std::get<1>(lastCb);
    auto& lastTileIds = std::get<2>(lastCb);
    if (lastOpId == task.opId) {
        lastTileIds.push_back(task.tileId);
        return;
    }

    // lastCb starts each polling pass with a sentinel op and no tiles. Do not
    // enter the shared-object callback or flush lazy queues for that empty batch.
    if (!lastTileIds.empty()) {
        PROFILE_BEGIN_L(processTaskBatchCB, LOG_LEVEL_2)
        cb(cbCtx, lastOpId, lastTileIds, lastTileCnt, curTid, g_lctx.cpuDim);
        PROFILE_END_L(processTaskBatchCB, LOG_LEVEL_2, curTid)
        flushAllLazyTiles(threadID);
        lastTileIds.clear();
    }

    lastOpId = task.opId;
    lastTileCnt = task.tileCnt;
    lastTileIds.push_back(task.tileId);
}

static inline const volatile int32_t* invalidateOwnedCondCachelines(uint32_t segBaseOff,
                                                                    uint32_t segSize)
{
    if (segSize == 0) {
        return nullptr;
    }
    // segBaseOff/segSize 为字节偏移; condBase 为 int32*, 转字节地址做 cacheline 刷新。
    uint8_t* const segByte = reinterpret_cast<uint8_t*>(g_lctx.condBase) + segBaseOff;

#ifdef ENABLE_PLATFORM_A5
    mk::cache::civac_range(segByte, segSize);
#endif
    return reinterpret_cast<const volatile int32_t*>(segByte);
}

// checkComplete 返回结果 (替代两个 out-param 指针 bool*/uint16_t*).
// AArch64 ABI: ≤16B struct 走 r0/r1 寄存器返回, 消除早退路径上调用方/被调用方间的栈 store/load 往返,
// 让 checkCompleteBatch 的 6 个累加器可常驻寄存器。内层体积大 (含 processTaskBatch/mk_err/ring walk),
// -O2 下大概率 out-of-line, 此时 out-param 必走内存而 return-struct 走寄存器, 收益更明确。
struct CheckCompleteResult {
    uint16_t callbackTriggered;  // 触发回调的 pre-notify 次数 (折进外层 finishCnt)
    uint16_t realCompleted;      // 真实完成 tile 数 (递减 runningAic/Aiv)
    bool     becameIdle;         // 本次调用使该核 runCnt 归零 (用于 unUsedAic/Aiv + has_ide 标记)
};

// 契约: 调用方 (checkCompleteBatch) 已在 B1 粗粒度守卫 (runningAic/Aiv>0) 下进入, 但单核仍可能
// runCnt==0 (该类有核在跑但本核空闲)。故保留入口 runCnt==0 早退: 与原版语义一致, 保证 inner
// 自给自足, 不依赖调用方 per-core 过滤 (B-fine 已移除, 因高频完成场景下它纯增判断开销)。
// B1 守卫对 "AIC 跑 / AIV 全空" 场景提供整段跳过收益; 对 "都在跑" 场景恒 true 近乎零成本。
static inline CheckCompleteResult checkComplete(int cid,
    uint16_t* const runCntBase, uint32_t* const finishedIdxBase, const volatile int32_t* condAddr,
    TileCallback cb, void* cbCtx, std::tuple<int, int, std::vector<int>>& lastCb, int32_t mixDone,
    mk::sched::CoreGroupScheduler* sched = nullptr,
    mk::sched::MixTracker* mixTracker = nullptr)
{
    (void)mixDone;
    CheckCompleteResult res{0, 0, false};
    uint16_t* const runCnt = &runCntBase[cid];
    if (likely(*runCnt == 0)) {
        return res;  // 本核空闲, 未变 idle (本就空闲)
    }
    auto& ci = g_lctx.coreInfo[cid];
#ifdef ENABLE_PLATFORM_A5
    const uint32_t cond = static_cast<uint32_t>(*condAddr);
#else
    // Match A3 set_cond: use the original per-core COND register transport.
    // The packed HBM slots are used only by A5 atomicAdd notifications.
    const uint32_t cond = static_cast<uint32_t>(*reinterpret_cast<volatile uint64_t*>(
        reinterpret_cast<char*>(ci.regBase) + SOC_AIC_SC_REG_COND_SPR_0_REG));
#endif
    const uint32_t delta = cond - finishedIdxBase[cid];
    if (delta == 0) {
        return res;  // running 但 cond 未推进, 核未变 idle (runCnt 仍 >0)
    }

#if defined(ENABLE_PRE_DISPATCH)
    if (unlikely(delta > static_cast<uint32_t>(*runCnt) * 2u)) {
#else
    if (unlikely(delta > *runCnt)) {
#endif
        mk_err("ERROR: invalid cond delta, tid=%d cid=%d cond=%u previous=%u delta=%u runCnt=%u lastDMB=%u ringConsumed=%llu\n",
               curTid, cid, static_cast<unsigned>(cond),
               static_cast<unsigned>(finishedIdxBase[cid]), static_cast<unsigned>(delta),
               static_cast<unsigned>(*runCnt), ci.lastDMB,
               static_cast<unsigned long long>(ci.ringConsumedIdx));
        return res;
    }
    mk::cache::dmb_sy();
    const uint16_t finishCnt = static_cast<uint16_t>(delta);

    uint16_t realCompletedTiles = 0;
    uint16_t callbackTriggered = 0;
    HostRingEntry* ring = ci.hostRing;
    const size_t ringMask = TASK_RING_SIZE - 1;
    size_t idx = static_cast<size_t>(ci.ringConsumedIdx) & ringMask;
    for (uint16_t step = 0; step < finishCnt; ++step) {
#if defined(ENABLE_PRE_DISPATCH)
        if (ci.preNotifyPending == 1) {
            ci.preNotifyPending = 0;
            realCompletedTiles++;
            // Physical MIX core-group reservation is released ONLY on real completion (+1),
            // never on the earlier pre-notify signal.
            const auto& doneEntry = ring[(ci.ringConsumedIdx - 1) & ringMask];
            const auto& doneTask = doneEntry.slot;
            if (doneTask.eleSlot.opType != OP_TYPE_MIX) {
                if (sched != nullptr) {
                    sched->completeSubCore(static_cast<uint32_t>(cid), false, false);
                }
            } else if (mixTracker != nullptr) {
                const auto status = mixTracker->recordCompletion(
                    doneEntry.mixSlot, doneEntry.mixRole,
                    doneTask.eleSlot.opId, doneTask.eleSlot.tileId);
                const bool mixDoneNow = (status == mk::sched::MixCompletionStatus::Completed);
                if (sched != nullptr &&
                    (mixDoneNow || status == mk::sched::MixCompletionStatus::Waiting)) {
                    sched->completeSubCore(static_cast<uint32_t>(cid), true, mixDoneNow);
                }
                if (status != mk::sched::MixCompletionStatus::Waiting &&
                    status != mk::sched::MixCompletionStatus::Completed) {
                    mk_err("MIX completion anomaly tid=%d cid=%d slot=%u role=%u op=%u tile=%u status=%u",
                           curTid, cid, doneEntry.mixSlot, doneEntry.mixRole,
                           doneTask.eleSlot.opId, doneTask.eleSlot.tileId,
                           static_cast<unsigned>(status));
                }
            }
            continue;
        }
        ci.preNotifyPending = 1;
#else
        // Without pre-dispatch every notification is a real completion.
        realCompletedTiles++;
#endif
        const auto& ringEntry = ring[idx];
        const auto& task = ringEntry.slot;
        ci.ringConsumedIdx++;
        callbackTriggered++;

        const uint8_t opType = task.eleSlot.opType;
        if (opType != OP_TYPE_MIX) {
#if !defined(ENABLE_PRE_DISPATCH)
            if (sched != nullptr) {
                sched->completeSubCore(static_cast<uint32_t>(cid), false, false);
            }
#endif
            processTaskBatch(cb, cbCtx, lastCb, ci.threadID, task.eleSlot);
        } else if (mixTracker != nullptr) {
#if defined(ENABLE_PRE_DISPATCH)
            const auto status = mixTracker->recordPreNotify(
                ringEntry.mixSlot, ringEntry.mixRole,
                task.eleSlot.opId, task.eleSlot.tileId);
            if (status == mk::sched::MixCompletionStatus::Completed) {
                processTaskBatch(cb, cbCtx, lastCb, ci.threadID, task.eleSlot);
            } else if (status != mk::sched::MixCompletionStatus::Waiting) {
                mk_err("MIX pre-notify anomaly tid=%d cid=%d slot=%u role=%u op=%u tile=%u status=%u",
                       curTid, cid, ringEntry.mixSlot, ringEntry.mixRole,
                       task.eleSlot.opId, task.eleSlot.tileId,
                       static_cast<unsigned>(status));
            }
#else
            const auto status = mixTracker->recordCompletion(
                ringEntry.mixSlot, ringEntry.mixRole,
                task.eleSlot.opId, task.eleSlot.tileId);
            const bool mixDoneNow = (status == mk::sched::MixCompletionStatus::Completed);
            if (sched != nullptr &&
                (mixDoneNow || status == mk::sched::MixCompletionStatus::Waiting)) {
                sched->completeSubCore(static_cast<uint32_t>(cid), true, mixDoneNow);
            }
            if (mixDoneNow) {
                processTaskBatch(cb, cbCtx, lastCb, ci.threadID, task.eleSlot);
            } else if (status != mk::sched::MixCompletionStatus::Waiting) {
                mk_err("MIX completion anomaly tid=%d cid=%d slot=%u role=%u op=%u tile=%u status=%u",
                       curTid, cid, ringEntry.mixSlot, ringEntry.mixRole,
                       task.eleSlot.opId, task.eleSlot.tileId,
                       static_cast<unsigned>(status));
            }
#endif
        }
        idx = (idx + 1) & ringMask;
    }
    *runCnt -= realCompletedTiles;
    res.callbackTriggered = callbackTriggered;
    res.realCompleted = realCompletedTiles;
    res.becameIdle = (*runCnt == 0);
    finishedIdxBase[cid] = cond;
    return res;
}

static uint64_t checkCompleteBatch(uint32_t startBID, uint32_t endBID,
                                   uint32_t aivBase, uint32_t vdc,
                                   const volatile int32_t* condSeg,
                                   uint32_t aicCondOff0, uint32_t aivCondOff0,
                                   TileCallback cb, void* cbCtx,
                                   std::tuple<int, int, std::vector<int>>& lastCb,
                                   AicpuLocal::ThreadInfo& tInfo,
                                   uint16_t threadID, int32_t mixDone,
                                   uint64_t* realFinishOut)
{
    if (realFinishOut != nullptr) {
        *realFinishOut = 0;
    }
    if (endBID <= startBID) {
        return 0;
    }
    uint16_t* const runCntBase = g_lctx.fastCoreInfo_RunningTaskCnt.data();
    uint32_t* const finishedIdxBase = g_lctx.fastCoreInfo_FinishedIdx8.data();

    uint32_t totalAicFinish = 0;
    uint32_t totalAivFinish = 0;
    uint32_t totalAicReal = 0;
    uint32_t totalAivReal = 0;
    uint32_t aicCoresBecameIdle = 0;
    uint32_t aivCoresBecameIdle = 0;

    // B1 粗粒度跳过: tInfo.runningAic==0 ⟺ 本线程所有 AIC 核 runCnt==0 (doLaunch 同时 ++两者,
    // checkComplete 同时 --两者, 严格同步), 可整段跳过 AIC 扫描, 省掉 perThreadCnt 次内层调用 + cond 读;
    // AIV 同理。外层 work loop 的 `if(runningAic|runningAiv)` 已保证至少一类在跑, 故两段不会同时被跳过。
    // 典型场景 "AIC 跑长 tile / AIV 全空" 直接受益; "都在跑" 场景守卫恒 true, 仅多一次比较, 近乎零成本。
    // 不做 per-core runCnt 预判 (B-fine): 高频完成场景下核大多在跑, 预判纯增分支且与 inner 入口早退重复;
    // inner 自带 runCnt==0 早退处理单核空闲, B1 守卫处理整类空闲, 两者分工不重叠。
    // 两段平铺后 cond 偏移推进与原嵌套循环一致 (AIC: 0..perThreadCnt-1; AIV: perThreadCnt..+perThreadCnt*vdc-1)。
    auto* const sched = &g_lctx.groupSchedulers[threadID];
    auto* const mixTracker = &g_lctx.mixTrackers[threadID];
    if (g_lctx.launchMode != mk::sched::LaunchMode::PureAiv && tInfo.runningAic > 0) {
        uint32_t aicCondOff = aicCondOff0;
        for (uint32_t bid = startBID; bid < endBID; ++bid) {
            const CheckCompleteResult r = checkComplete(static_cast<int>(bid),
                                                         runCntBase, finishedIdxBase,
                                                         condSeg + aicCondOff,
                                                         cb, cbCtx, lastCb, mixDone,
                                                         sched, mixTracker);
            totalAicFinish += r.callbackTriggered;
            totalAicReal += r.realCompleted;
            aicCoresBecameIdle += static_cast<uint32_t>(r.becameIdle);
            ++aicCondOff;
        }
    }
    if (g_lctx.launchMode != mk::sched::LaunchMode::PureCube && tInfo.runningAiv > 0) {
        uint32_t aivCondOff = aivCondOff0;
        uint32_t vecBase = aivBase;
        for (uint32_t bid = startBID; bid < endBID; ++bid) {
            for (uint32_t sbid = 0; sbid < vdc; ++sbid) {
                const CheckCompleteResult r = checkComplete(static_cast<int>(vecBase + sbid),
                                                             runCntBase, finishedIdxBase,
                                                             condSeg + aivCondOff,
                                                             cb, cbCtx, lastCb, mixDone,
                                                             sched, mixTracker);
                totalAivFinish += r.callbackTriggered;
                totalAivReal += r.realCompleted;
                aivCoresBecameIdle += static_cast<uint32_t>(r.becameIdle);
                ++aivCondOff;
            }
            vecBase += vdc;
        }
    }

    if (totalAicReal > 0) {
        if (likely(tInfo.runningAic >= totalAicReal)) {
            tInfo.runningAic -= totalAicReal;
        } else {
            mk_err("ERROR: checkCompleteBatch tInfo.runningAic < totalAicReal, curTid=%d runningAic=%u totalAicReal=%u\n",
                   curTid, tInfo.runningAic, totalAicReal);
        }
    }
    if (totalAivReal > 0) {
        if (likely(tInfo.runningAiv >= totalAivReal)) {
            tInfo.runningAiv -= totalAivReal;
        } else {
            mk_err("ERROR: checkCompleteBatch tInfo.runningAiv < totalAivReal, curTid=%d runningAiv=%u totalAivReal=%u\n",
                   curTid, tInfo.runningAiv, totalAivReal);
        }
    }

    if (totalAicReal > 0 || totalAivReal > 0) {
        refreshThreadIdleFlags(threadID);
    }
    tInfo.threadTileFinishCnt += static_cast<long>(totalAicReal + totalAivReal);

    if (realFinishOut != nullptr) {
        *realFinishOut = static_cast<uint64_t>(totalAicReal) + totalAivReal;
    }
    return static_cast<uint64_t>(totalAicFinish) + totalAivFinish;
}

extern "C" int lazyTileLaunch(int opCode, int tileId, int tileCnt, void* data, void *dependInfo)
{
    mk_debug("lazyTileLaunch: opCode=%d tileId=%d tileCnt=%d", opCode, tileId, tileCnt);
    const int tid = curTid;
    TaskEle *slot = allocatePooledTask(tid);
    slot->opId = opCode;
    slot->tileId = tileId;
    slot->tileCnt = tileCnt;
    slot->taskMode = 0;
    slot->data = data;
    slot->dependInfo = (struct CounterSyncInfo *)dependInfo;
    const uint32_t opType = g_lctx.opCtx[opCode].type;
    slot->opType = static_cast<uint8_t>(opType);
    slot->dispatchHeader = packDispatchHeader(static_cast<uint16_t>(opCode),
                                              static_cast<uint16_t>(tileId),
                                              static_cast<uint16_t>(tileCnt),
                                              opType);
    slot->launchMeta = packLaunchMeta(g_lctx.opCtx[opCode].kernel_type,
                                      (const CounterSyncInfo *)dependInfo,
                                      g_lctx.opCtx[opCode].syncMeta, curTid);
    slot->addr = g_lctx.opCtx[opCode].addr;
    slot->mix_aiv_offset = g_lctx.opCtx[opCode].mix_aiv_offset;
    slot->args_offset = g_lctx.opCtx[opCode].args_offset;
    slot->tiling_offset = g_lctx.opCtx[opCode].tiling_offset;

    auto& lazy = g_lazyTileInfo[tid];
    if (opType == OP_TYPE_VEC) {
        lazy.indexAiv.push_back(slot);
        if (lazy.indexAiv.size() >= LAZY_AIV_ENQUEUE_MIN) {
            lazyEnqueAivTiles(tid);
        }
    } else if (opType == OP_TYPE_MIX) {
        lazy.indexMix.push_back(slot);
        lazy.mixCnts++;
        if (lazy.indexMix.size() >= LAZY_AIC_ENQUEUE_MIN) {
            lazyEnqueMixTiles(tid);
        }
    } else {
        lazy.indexAic.push_back(slot);
        if (lazy.indexAic.size() >= LAZY_AIC_ENQUEUE_MIN) {
            lazyEnqueAicTiles(tid);
        }
    }
    return 0;
}

extern "C" int dispatchTask(int opCode, int tileId, int tileCnt, void *data, void *dependInfo)
{
    // Keep queued task storage alive if this scheduler has already issued
    // its share of a full-width MIX operator.
    if (fullWidthMixEnabled && g_lctx.opCtx[opCode].type == OP_TYPE_MIX &&
        tileCnt == g_lctx.blockDim && g_lctx.blockDim <= 64) {
        return lazyTileLaunch(opCode, tileId, tileCnt, data, dependInfo);
    }
    auto task = TaskEle();

    task.opId = opCode;
    task.tileId = tileId;
    task.tileCnt = tileCnt;
    task.data = data;
    task.dependInfo = (struct CounterSyncInfo *)dependInfo;
    auto opType = g_lctx.opCtx[opCode].type;
    task.opType = static_cast<uint8_t>(opType);
    task.dispatchHeader = packDispatchHeader(static_cast<uint16_t>(opCode),
                                             static_cast<uint16_t>(tileId),
                                             static_cast<uint16_t>(tileCnt),
                                             opType);
    task.launchMeta = packLaunchMeta(g_lctx.opCtx[opCode].kernel_type,
                                     (const CounterSyncInfo *)dependInfo,
                                     g_lctx.opCtx[opCode].syncMeta, curTid);
    task.addr = g_lctx.opCtx[opCode].addr;
    task.mix_aiv_offset = g_lctx.opCtx[opCode].mix_aiv_offset;
    task.args_offset = g_lctx.opCtx[opCode].args_offset;
    task.tiling_offset = g_lctx.opCtx[opCode].tiling_offset;
    const uint32_t vdc = static_cast<uint32_t>(g_lctx.vdc);
    if (opType == OP_TYPE_VEC) {
        g_lctx.tileLaunchedCnt.fetch_add(1, std::memory_order_relaxed);
    } else if (opType == OP_TYPE_MIX) {
        g_lctx.tileLaunchedCnt.fetch_add(1 + vdc, std::memory_order_relaxed);
    } else {
        g_lctx.tileLaunchedCnt.fetch_add(1, std::memory_order_relaxed);
    }
    if (!tryLaunchScheduledTask(curTid, task, mk::sched::kTaskRingUsable, mk::sched::kTaskRingUsable, true)) {
        auto& ti = g_lctx.tInfo[curTid];
        if (opType == OP_TYPE_VEC) {
            ti.pendingVec.push_back(task);
        } else if (opType == OP_TYPE_MIX) {
            ti.pendingMix.push_back(task);
        } else {
            ti.pendingCube.push_back(task);
        }
    }
    return 0;
}

extern "C" int notifyDispatch(int requireThreadId)
{
    auto* tInfo = g_lctx.tInfo.data();
    const size_t n = g_lctx.tInfo.size();
    for (size_t i = 0; i < n; ++i) {
        __atomic_store_n(&(tInfo[i].dispatchSignal), static_cast<uint8_t>(i != static_cast<size_t>(requireThreadId)),
                         __ATOMIC_RELEASE);
    }
    return 0;
}

void uninitialed()
{
    std::lock_guard<std::mutex> guard(g_lk);
    if (g_inited) {
        g_inited = false;
    }
}

extern "C" void* pullTask()
{
    std::unique_lock<std::mutex> lock(queue_mtx);
    void* data = mq_data_queue.front();
    mq_data_queue.pop();
    return data;
}

extern "C" void pushTask(void* data)
{
    std::unique_lock<std::mutex> lock(queue_mtx);
    mq_data_queue.push(data);
}

// 最后一个callback执行结束调用此函数, 通知aigent 算子所有算子都结束
extern "C" void notifyTaskDone()
{
    mk_info("==========notifyTaskDone: begin=================");
    {
        std::unique_lock<std::mutex> lock(mtx2);
        mk_info("==========notifyTaskDone cv2_ready = true=================");
        cv2_ready = true;
    }
    mk_info("==========notifyTaskDone cv2.notify all=================");
    cv2.notify_all();
}

// attention ffn daemon service
void afd_service(TileCallback cb, AicpuCtxArgs* args, int opCode, int tileId, int tileCnt)
{
    mk_info("================== executing afd_service======================");
    while (true) {
        std::unique_lock<std::mutex> lock(mtx1);
        mk_info("==================waiting cv1 notify operation===========");
        cv1.wait(lock, [] { return cv1_ready == true; });
        cv1_ready = false;
        args->cbData = pullTask();
        mk_info("==============afd_service call cb with opCode 2");
        cb(args->cbData, TILE_OP_TASK, {0}, 1, curTid, g_lctx.cpuDim); // data, opCode, tileId, tileCnt
    }
}

int start_afd_service(TileCallback cb, AicpuCtxArgs* args, int opCode, int tileId, int tileCnt)
{
    mk_info("==================start afd_service======================");
    int ret = 0;
    std::thread worker(afd_service, cb, args, opCode, tileId, tileCnt);
    worker.detach();
    return ret;
}

void bind_thread_to_core(int core_id)
{
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(static_cast<size_t>(core_id), &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

// A5 exposes enough cores for a scheduler thread to have well over ten idle
// destinations. A larger fixed batch amortizes ring metadata traffic while
// keeping the stack buffer and every dequeue request bound by the same value.
#define DEQUEUE_MAX 32U

extern "C" int testFunc(void* _args)
{
    mk_debug("testFunc start");
    auto args = (AicpuCtxArgs*)_args;
    // AIVEC=1 MIX=2 (note tid==0 validates launchLayout once under g_lk)
    auto ctx = (AicCtx*)args->ctx;
    INIT_PROFILE(args->aicpuDim, (ctx->profileFlags & MEGA_PROFILE_AICPU) != 0, ctx->profileFilterLevel)
    SET_PROFILE_GRAPH_ID(args->graphId)
    PROFILE_BEGIN_L(prepare, LOG_LEVEL_1)
    uint32_t flags = args->flags;
    TileCallback cb;
    void* cbData;
    // get callback
    {
        auto it = g_funcMap.find(ctx->cbHash);
        mk_debug("testFunc: cbHash=%zu found=%d g_funcMap.size=%zu cbData=%p flags=%u opLen=%u",
                 static_cast<size_t>(ctx->cbHash), (it != g_funcMap.end()), g_funcMap.size(), args->cbData, flags,
                 ctx->opLen);
        if (it == g_funcMap.end()) {
            mk_err("testFunc: cbHash %zu not found in g_funcMap (size=%zu), loadCb may have failed!",
                   static_cast<size_t>(ctx->cbHash), g_funcMap.size());
            return -1;
        }
        cb = it->second;
        cbData = args->cbData;
    }
    // 初始化地址空间
    {
        int32_t tmp_val = -1;
        g_devId.compare_exchange_weak(tmp_val, ctx->devId);
#if MEGAKERNEL_KO_ENABLE
        pthread_once(&g_doOnce, onceRoutine);
#endif
    }

    int tid = -1;
    uint32_t totalThread = args->aicpuDim;
    uint32_t totalDim = ctx->blockDim;
    // scheduler初始化
    {
        static int initId;
        {
            std::lock_guard<std::mutex> guard(g_lk);
            if (g_inited == false) {
                initId = 0;
                g_inited = true;
                MK_ASSERT(0 == pthread_barrier_init(&g_barrier, nullptr, totalThread));
            }
            tid = initId++;
            curTid = tid;
            if ((ctx->profileFlags & MEGA_PROFILE_HOST_EXPORT) && g_profile_enabled)
                g_cur_event_id[curTid * LONG_STRIPE] = 0;
        }
        if (!tid) {
            // init local ctx
            mk_info("testFunc: init local ctx.");
            mk_info("kernel_launch_barrier reset with aicpuDim: %u ", args->aicpuDim);
            kernel_launch_barrier_.init(args->aicpuDim);
            const auto layout = mk::sched::computeLaunchLayout(
                args->kernel_type, totalDim, ctx->aicCnt, ctx->aivCnt);
            ::aiv = (layout.mode == mk::sched::LaunchMode::PureAiv);
            g_lctx.launchMode = layout.mode;
            g_lctx.launchLayout = layout;
            g_lctx.blockDim = totalDim;
            g_lctx.cpuDim = totalThread;
            g_lctx.vdc = static_cast<int32_t>(layout.vdc);
            g_lctx.opCtx = ctx->opCtx;
            g_lctx.handshakeStatus = 0;
            if (!layout.valid) {
                mk_err("Invalid launch layout: kernel_type=%u blockDim=%u aicCnt=%u aivCnt=%u",
                       args->kernel_type, totalDim, ctx->aicCnt, ctx->aivCnt);
                g_lctx.handshakeStatus = -EINVAL;
            }
            g_lctx.condBase = static_cast<int32_t*>(args->condRegion);
            MK_ASSERT(g_lctx.condBase != nullptr);
            MK_ASSERT((reinterpret_cast<uintptr_t>(g_lctx.condBase) & 63U) == 0);
            /* Graph identity from the launch scope; stamped into every AICPU
             * and AICore profile event.  Set before the barrier so all worker
             * threads see the same value.  0 = legacy/unset. */
            g_lctx.graphId = args->graphId;
#ifdef ENABLE_PLATFORM_A3
            g_aicRegBase = reinterpret_cast<void *>(args->regBaseAddr);
#endif
#ifdef ENABLE_PLATFORM_A5
            for (int i = 0; i< DAV_3510::MAX_CORE; ++i) {
                uint32_t dieBase = (i / 18) * 54;
                uint32_t local = i % 18;
                uint64_t base = args->regsAddr[dieBase + local];
                g_regs[dieBase + local] = base;
                g_regs[dieBase + 18 + local * 2] = base + REG_AIC_CORE_CUBE_VECTOR_OFFSET;
                g_regs[dieBase + 18 + local * 2 + 1] = base + 2 * REG_AIC_CORE_CUBE_VECTOR_OFFSET;
                mk_info("g_cubeRegs[%d] = %llx\n", dieBase + local, g_regs[dieBase + local]);
                mk_info("g_cubeRegs[%d] = %llx\n", dieBase + 18 + local * 2, g_regs[dieBase + 18 + local * 2]);
                mk_info("g_cubeRegs[%d] = %llx\n", dieBase + 18 + local * 2 + 1, g_regs[dieBase + 18 + local * 2 + 1]);
            }
#endif
            if (g_lctx.handshakeStatus == 0) {
                g_lctx.handshakeStatus = handShakeAic(ctx, totalDim, totalThread);
            }
#if MEGAKERNEL_KO_ENABLE
            if (g_lctx.handshakeStatus == 0) {
                for (uint32_t i = layout.hsStart; i < layout.hsEnd; i++) {
                    auto& ci = g_lctx.coreInfo[i];
                    if (ci.al != nullptr) {
                        setReg32(ci.globalBlockID, REG_SPR_FAST_PATH_ENABLE, REG_SPR_FAST_PATH_OPEN);
                    }
                }
            }
#endif
            g_taskQueueAic = rte_ring_create(MEGA_KERNEL_TASK_SIZE, 0, g_rings_pool[0]);
            g_taskQueueAiv = rte_ring_create(MEGA_KERNEL_TASK_SIZE, 0, g_rings_pool[1]);
            g_taskQueueMix = rte_ring_create(MEGA_KERNEL_TASK_SIZE, 0, g_rings_pool[2]);
            g_lctx.tileLaunchedCnt = 0;
            g_lctx.tileFinishedCnt = 0;

            // thread info init
            {
                uint32_t perThreadCnt = (g_lctx.blockDim + totalThread - 1) / totalThread;
                const uint32_t segCidCnt = perThreadCnt * (1 + static_cast<uint32_t>(g_lctx.vdc));
                const uint32_t segSize = (segCidCnt * 4u + 63u) & ~63u;  // 每核 4 字节 int32, 64B 对齐
                // cond region 按线程分段, 每段 segSize 字节(64 对齐)。
                // 校验总大小不超 cond region。
                MK_ASSERT(static_cast<uint64_t>(totalThread) * segSize <= MEGA_COND_REGION_SIZE);
                g_lctx.tInfo.resize(totalThread);
                for (uint32_t i = 0; i < totalThread; i++) {
                    auto& x = g_lctx.tInfo[i];
                    x.dispatchSignal = 0;
                    x.startBID = std::min(i * perThreadCnt, totalDim);
                    x.endBID = std::min(x.startBID + perThreadCnt, totalDim);
                    x.threadTileFinishCnt = 0;
                    x.threadTileLaunchCnt = 0;
                    x.unUsedAic = 0;
                    x.unUsedAiv = 0;
                    x.runningAic = 0;
                    x.runningAiv = 0;
                    x.lastAicBID = x.endBID;
                    x.lastAivBID = static_cast<uint32_t>(g_lctx.blockDim) +
                                   x.endBID * static_cast<uint32_t>(std::max<int32_t>(g_lctx.vdc, 1));
                    // cond 段布局(与 handShakeAic 同公式): 段大小 segSize 为字节偏移 (每核 4 字节, 64B 对齐,
                    // 按 perThreadCnt 均匀划分, 即使末线程 cubeRange 较小, 段仍按 perThreadCnt 留位,
                    // 与 handShakeAic 的 condAddr 一致)。
                    x.condSegBaseOff = i * segSize;
                    x.condSegSize = segSize;
                    mk_info("thread %u startBID %u endBID %u", i, x.startBID, x.endBID);
                }
            }

            for (auto i = 0; i < g_lctx.cpuDim; ++i) {
                g_taskPools[i].clear();
            }
            {
                std::lock_guard<std::mutex> lk(g_lctx.overflowMtx);
                g_lctx.overflowAic.clear();
                g_lctx.overflowAiv.clear();
                g_lctx.overflowMix.clear();
            }
            g_lctx.quitCoord.reset(layout.hsEnd);

            g_lazyTileInfo.resize(g_lctx.cpuDim);
            g_lctx.mixTrackers.resize(g_lctx.cpuDim);
            g_lctx.groupSchedulers.resize(g_lctx.cpuDim);
            for (auto i = 0; i < g_lctx.cpuDim; ++i) {
                auto& ti = g_lctx.tInfo[i];
                ti.pendingMix.clear();
                ti.pendingCube.clear();
                ti.pendingVec.clear();
                g_lazyTileInfo[i].indexAiv.reserve(LAZY_SIZE_MAX);
                g_lazyTileInfo[i].indexAic.reserve(LAZY_SIZE_MAX);
                g_lazyTileInfo[i].indexMix.reserve(LAZY_SIZE_MAX);
                g_lazyTileInfo[i].mixCnts = 0;
                const uint32_t grpCnt = ti.endBID - ti.startBID;
                g_lctx.mixTrackers[i].reset(std::max<size_t>(64, static_cast<size_t>(grpCnt) * TASK_RING_SIZE * 2));
                g_lctx.groupSchedulers[i].init(
                    ti.startBID, ti.endBID,
                    static_cast<uint32_t>(g_lctx.blockDim),
                    static_cast<uint32_t>(g_lctx.vdc),
                    g_lctx.launchMode);
                refreshThreadIdleFlags(i);
            }
        }
    }
    pthread_barrier_wait(&g_barrier);
    if (g_lctx.handshakeStatus != 0) {
        const int errRet = g_lctx.handshakeStatus;
        pthread_barrier_wait(&g_barrier);
        if (!tid) {
            uninitialed();
            pthread_barrier_destroy(&g_barrier);
        }
        return errRet;
    }
    fullWidthMixEnabled = flags == MEGA_KERNEL_NORMAL_MODE;
    fullWidthMixUsed.assign(ctx->opLen, 0);
    PROFILE_END_L(prepare, LOG_LEVEL_1, curTid)
    mk_info("barrier done");

    auto checkFinish = [&] {
        if (flags == MEGA_KERNEL_LONG_RUN_MODE) {  // long running mode
            sched_yield();
            return false;
        }
        long tfc = g_lctx.tileFinishedCnt.load(std::memory_order_acquire);
        long tlc = g_lctx.tileLaunchedCnt.load(std::memory_order_relaxed);
        return tlc == tfc;
    };
    // TRACE_END(startup)
    auto& ci = g_lctx.tInfo[tid];
    const uint32_t vdc = static_cast<uint32_t>(g_lctx.vdc);
    uint32_t aicThresh = (ci.endBID - ci.startBID) * 2;
    uint32_t aivThresh = (ci.endBID - ci.startBID) * vdc * 2;
    // 调度主逻辑
    PROFILE_BEGIN_L(firstCB, LOG_LEVEL_1)
    if (!tid) {
        if (flags == MEGA_KERNEL_NORMAL_MODE) {
            mk_debug("testFunc: calling first cb with opCode=-1 cbData=%p", args->cbData);
            static const std::vector<int> initialTileIds;
            int cbRet = cb(args->cbData, -1, initialTileIds, 1, curTid, static_cast<int>(g_lctx.cpuDim));
            mk_debug("testFunc: first cb returned %d, tileLaunchedCnt=%ld lazyAic=%zu lazyAiv=%zu lazyMix=%zu",
                     cbRet, g_lctx.tileLaunchedCnt.load(),
                     g_lazyTileInfo[tid].indexAic.size(), g_lazyTileInfo[tid].indexAiv.size(),
                     g_lazyTileInfo[tid].indexMix.size());
            flushAllLazyTiles(tid);
            mk_debug("testFunc: after flushAllLazyTiles, tileLaunchedCnt=%ld", g_lctx.tileLaunchedCnt.load());
        } else if (flags == MEGA_KERNEL_LONG_RUN_MODE) {
            // start a thread for long running mode
            std::call_once(aicpu_agent_flag, start_afd_service, cb, args, TILE_OP_TASK, 0, 1);
        }
    }

    pthread_barrier_wait(&g_barrier);
    PROFILE_END_L(firstCB, LOG_LEVEL_1, curTid)

    /* Stamp all AICPU work-loop events with the current graph identity so
     * target_work and draft_work can be distinguished in the trace. */
    SET_PROFILE_GRAPH_ID(g_lctx.graphId)
    PROFILE_BEGIN_L(work, LOG_LEVEL_1)
    int cidTmp = -1;
    int vidTmp = -1;
    uint32_t available = 0;
    uint64_t finishCnt;

    // A scheduler thread executes this function once per forward. Keep the
    // vector capacity across invocations to avoid allocator traffic on the
    // callback hot path.
    static thread_local std::tuple<int, int, std::vector<int>> lastCb;
    // perThreadCnt 与 cond 段布局参数(handShakeAic / 线程划分同公式), 循环外算一次。
    const uint32_t perThreadCnt = (static_cast<uint32_t>(g_lctx.blockDim) + g_lctx.cpuDim - 1) / g_lctx.cpuDim;
    // Pass-invariants for checkComplete: constant across the per-core polling
    // loop (this thread owns all polled cores, so tInfo == ci is fixed, and
    // mixDone = 1+vdc is graph-global).
    const int32_t mixDone = 1 + static_cast<int32_t>(vdc);

    // 轮询退避: 累计连续"无完成"轮询次数。核心在跑长 tile (如 fp8 matmul 等 all_reduce 依赖)
    // 时, 单次 civac/ivac+dsb 成本被高频空转放大 (活跃 decode 达 45 万次轮询)。连续 IDLE_POLL_BACKOFF
    // 次无完成后插入 cpu_relax (ARM yield 提示, 非 sleep), 抑制空转自旋频率; 一旦有完成立即清零,
    // 不影响热路径完成检测延迟 (yield 约等于 0 延迟, 下一次轮询即可探测到完成)。
    constexpr uint32_t IDLE_POLL_BACKOFF_THRESHOLD = 32;
    uint32_t consecutiveIdlePolls = 0;

    for (; (ci.threadTileFinishCnt != ci.threadTileLaunchCnt) ||
           !ci.pendingMix.empty() || !ci.pendingCube.empty() || !ci.pendingVec.empty() ||
           (checkFinish() == false);) {
        PROFILE_BEGIN_L(checkComplete, LOG_LEVEL_2)
        finishCnt = 0;
        // 关键优化: runningAic/runningAiv 是本线程所有核上"真实在运行"的任务数 (基于真实完成递减,
        // 非 pre-notify 提前通知)。doLaunch 同时 ++runningTaskCnt 与 ++runningAic/Aiv; checkComplete 同时
        // --runningTaskCnt(真实完成) 与 -=runningAic/Aiv(真实完成)。因此 runningAic+runningAiv==0 ⟺ 本线程
        // 所有核 runningTaskCnt==0 (核确实空闲, 非仅被提前通知过) ⟺ checkComplete 对所有核都走
        // runningTaskCnt==0 早退路径返回 0。此时跳过整个 (endBID-startBID)*(1+vdc) 次轮询, finishCnt(回调
        // 计数) 必为 0, 直接进入 dispatch/launch 阶段。提前通知仅提前触发 callback (掩盖 aicpu 开销),
        // 不递减 runningAic/Aiv -- 故调度器不会因提前通知误判核空闲而向繁忙 aicore 下发 (负载不均根因
        // 已消除)。
        if (ci.runningAic | ci.runningAiv) {
            std::get<2>(lastCb).clear();
            std::get<0>(lastCb) = -10086;  // 为什么是-10086，防止被cb识别为opcode -1
            // Batched HBM cond read: invalidate the cachelines covering this
            // thread's owned cores once, then read int32 slots directly from the segment.
            // The first slot load fetches its whole 64B line, replacing one MMIO read
            // per core while avoiding a second scatter/copy pass.
            PROFILE_BEGIN_L(loadOwnedCondCachelines, LOG_LEVEL_2)
                        const volatile int32_t* condSeg =
                            invalidateOwnedCondCachelines(ci.condSegBaseOff, ci.condSegSize);
            PROFILE_END_L(loadOwnedCondCachelines, LOG_LEVEL_2, curTid)
            PROFILE_BEGIN_L(realCheckComplete, LOG_LEVEL_2)
            uint64_t realFinishCnt = 0;
            finishCnt += checkCompleteBatch(ci.startBID, ci.endBID,
                                            totalDim + ci.startBID * vdc, vdc,
                                            condSeg,
                                            0, // aicCondOff0
                                            perThreadCnt, // aivCondOff0
                                            cb, cbData, lastCb, ci,
                                            static_cast<uint16_t>(tid), mixDone,
                                            &realFinishCnt);
            PROFILE_END_L(realCheckComplete, LOG_LEVEL_2, curTid)
            if (finishCnt > 0) {
                if (!std::get<2>(lastCb).empty()) {
                    PROFILE_BEGIN_L(processTaskBatchCB, LOG_LEVEL_2)
                    cb(cbData, std::get<0>(lastCb), std::get<2>(lastCb), std::get<1>(lastCb), curTid,
                        static_cast<int>(totalThread));
                    PROFILE_END_L(processTaskBatchCB, LOG_LEVEL_2, curTid)
                    flushAllLazyTiles(tid);
                }
            }
            if (realFinishCnt > 0) {
                g_lctx.tileFinishedCnt.fetch_add(realFinishCnt, std::memory_order_release);
            }
            // 轮询退避: 本轮 running 非零却无任何完成 (核仍在跑, cond 未推进), 累计连续空闲轮询;
            // 达阈值后 cpu_relax (yield 提示) 抑制空转自旋, 降低无完成时的 ivac+dsb 频率。有完成
            // (realFinishCnt>0 或 finishCnt>0 即 callback 触发过) 立即清零, 热路径不受影响。
            if (realFinishCnt == 0 && finishCnt == 0) {
                if (++consecutiveIdlePolls >= IDLE_POLL_BACKOFF_THRESHOLD) {
                    cpu_relax();
                }
            } else {
                consecutiveIdlePolls = 0;
            }
        }
#ifdef ENABLE_DISPATCH_TASKS
        handleDispatchedTasks(cb);
#endif
        auto hasIdeAic = [&] {
            for (uint32_t i = 0; i < totalThread; ++i) {
                if (g_thread_has_ide_aic[i].value.load(std::memory_order_relaxed)) {
                    return true;
                }
            }
            return false;
        };
        auto hasIdeAiv = [&] {
            for (uint32_t i = 0; i < totalThread; ++i) {
                if (g_thread_has_ide_aiv[i].value.load(std::memory_order_relaxed)) {
                    return true;
                }
            }
            return false;
        };
        auto hasIdeMix = [&] {
            for (uint32_t i = 0; i < totalThread; ++i) {
                if (g_thread_has_ide_mix[i].value.load(std::memory_order_relaxed)) {
                    return true;
                }
            }
            return false;
        };

        PROFILE_END_L(checkComplete, LOG_LEVEL_2, curTid)

        drainPendingTasks(tid, mk::sched::kTaskRingUsable, mk::sched::kTaskRingUsable);

        auto drainSharedOverflow = [&](std::deque<TaskEle*> &overflow, struct rte_ring *requeueRing, bool markDrainVictim) {
            std::vector<TaskEle*> batch;
            {
                std::lock_guard<std::mutex> lk(g_lctx.overflowMtx);
                const size_t limit = std::min<size_t>(overflow.size(), DEQUEUE_MAX);
                for (size_t k = 0; k < limit; ++k) {
                    batch.push_back(overflow.front());
                    overflow.pop_front();
                }
            }
            for (TaskEle *ov : batch) {
                if (ov == nullptr) continue;
                TaskEle localEle = *ov;
                auto &opCtx = ctx->opCtx[localEle.opId];
                localEle.opType = static_cast<uint8_t>(opCtx.type);
                const bool markDrain = markDrainVictim || (opCtx.type == OP_TYPE_MIX);
                bool fwSkipped = false;
                if (!tryLaunchScheduledTask(tid, localEle, mk::sched::kTaskRingUsable,
                                            mk::sched::kTaskRingUsable, markDrain, &fwSkipped)) {
                    if (fwSkipped) {
                        enqueueOrOverflow(requeueRing, overflow, &ov, 1);
                        continue;
                    } else if (localEle.opType == OP_TYPE_MIX) {
                        ci.pendingMix.push_back(localEle);
                    } else if (localEle.opType == OP_TYPE_CUBE) {
                        ci.pendingCube.push_back(localEle);
                    } else {
                        ci.pendingVec.push_back(localEle);
                    }
                }
                releasePooledTask(ov);
            }
        };

        auto &sched = g_lctx.groupSchedulers[tid];
        const uint32_t idleMixCnt = sched.launchableIdleMixCount();
        TaskEle* ele[DEQUEUE_MAX] = {nullptr};

        if ((ci.startBID < ci.endBID) && ci.pendingMix.empty() &&
            (idleMixCnt != 0 || !hasIdeMix())) {
            drainSharedOverflow(g_lctx.overflowMix, g_taskQueueMix, true);
            uint32_t dequeueRet = rte_ring_dequeue_burst_elem(g_taskQueueMix, (void**)(&ele[0]), sizeof(TaskEle*),
                std::max(1U, std::min(DEQUEUE_MAX, std::max(idleMixCnt, 1U))), &available);
            if (dequeueRet > 0) {
                for (uint32_t j = 0; j < dequeueRet; j++) {
                    if (likely(ele[j]->taskMode != MEGA_KERNEL_TASK_MODE)) {
                        bool fwSkipped = false;
                        if (!tryLaunchScheduledTask(tid, *ele[j], mk::sched::kTaskRingUsable,
                                                    mk::sched::kTaskRingUsable, true, &fwSkipped)) {
                            if (fwSkipped) {
                                enqueueOrOverflow(g_taskQueueMix, g_lctx.overflowMix, &ele[j], 1);
                                continue;
                            } else if (ele[j]->opType == OP_TYPE_MIX) {
                                ci.pendingMix.push_back(*ele[j]);
                            } else {
                                ci.pendingCube.push_back(*ele[j]);
                            }
                        }
                        releasePooledTask(ele[j]);
                    } else {
                        mk_info("kernel launch real task..........");
                        kernel_launch_barrier_.wait();
                        for (uint32_t bid = ci.startBID; bid < ci.endBID; ++bid) {
                            TaskEle e;
                            e.data = ele[j]->data;
                            e.opId = ele[j]->opId;
                            e.tileCnt = ele[j]->tileCnt;
                            e.tileId = static_cast<int>(bid);
                            e.opType = ele[j]->opType;
                            e.dispatchHeader = packDispatchHeader(ele[j]->opId,
                                                                  static_cast<uint16_t>(bid),
                                                                  ele[j]->tileCnt,
                                                                  ele[j]->opType);
                            e.launchMeta = ele[j]->launchMeta;
                            e.dependInfo = ele[j]->dependInfo;
                            e.addr = ele[j]->addr;
                            e.mix_aiv_offset = ele[j]->mix_aiv_offset;
                            e.args_offset = ele[j]->args_offset;
                            e.tiling_offset = ele[j]->tiling_offset;
                            g_lctx.groupSchedulers[tid].tryAcquireSpecificMixGroup(bid);
                            const uint16_t mixSlot = g_lctx.mixTrackers[tid].allocate(
                                e.opId, static_cast<uint16_t>(bid), e.tileCnt,
                                static_cast<uint16_t>(bid), vdc);
                            doLaunch(bid, e, mixSlot, 0);
                            const uint32_t vecBase = totalDim + bid * vdc;
                            for (uint32_t i = 0; i < vdc; ++i) {
                                doLaunch(vecBase + i, e, mixSlot, static_cast<uint8_t>(i + 1));
                            }
                            refreshThreadIdleFlags(tid);
                        }
                    }
                }
            }
        }

        if ((ci.startBID < ci.endBID) && ci.pendingCube.empty() &&
            (ci.unUsedAic != 0 || (!hasIdeAic() && sched.hasPureCubeCapacity(mk::sched::kTaskRingUsable)))) {
            drainSharedOverflow(g_lctx.overflowAic, g_taskQueueAic, false);
        }

        if ((ci.startBID < ci.endBID) && ci.pendingCube.empty() &&
            (ci.unUsedAic != 0 || (!hasIdeAic() && sched.hasPureCubeCapacity(mk::sched::kTaskRingUsable)))) {
            PROFILE_BEGIN_L(dequeueRteAIC, LOG_LEVEL_2)
            uint32_t dequeueRet = rte_ring_dequeue_burst_elem(g_taskQueueAic, (void**)(&ele[0]), sizeof(TaskEle*),
                std::max(1U, std::min(DEQUEUE_MAX, std::max(ci.unUsedAic, 1U))), &available);
            PROFILE_END_L(dequeueRteAIC, LOG_LEVEL_2, curTid)
            PROFILE_BEGIN_L(doLaunchAIC, LOG_LEVEL_2)
            if (dequeueRet > 0) {
                for (uint32_t j = 0; j < dequeueRet; j++) {
                    if (likely(ele[j]->taskMode != MEGA_KERNEL_TASK_MODE)) {
                        PROFILE_BEGIN_L(enqueueAIC, LOG_LEVEL_2)
                        bool fwSkipped = false;
                        if (!tryLaunchScheduledTask(tid, *ele[j], mk::sched::kTaskRingUsable,
                                                    mk::sched::kTaskRingUsable, false, &fwSkipped)) {
                            if (fwSkipped) {
                                enqueueOrOverflow(g_taskQueueMix, g_lctx.overflowMix, &ele[j], 1);
                                continue;
                            } else if (ele[j]->opType == OP_TYPE_MIX) {
                                ci.pendingMix.push_back(*ele[j]);
                            } else {
                                ci.pendingCube.push_back(*ele[j]);
                            }
                        }
                        releasePooledTask(ele[j]);
                        PROFILE_END_L(enqueueAIC, LOG_LEVEL_2, curTid)
                    } else {
                        mk_info("kernel launch real task..........");
                        // 每个线程都拿到任务之后才启动对应数量的任务
                        kernel_launch_barrier_.wait();
                        for (uint32_t bid = ci.startBID; bid < ci.endBID; ++bid) {
                            TaskEle e;
                            e.data = ele[j]->data;
                            e.opId = ele[j]->opId;
                            e.tileCnt = ele[j]->tileCnt;
                            e.tileId = static_cast<int>(bid);
                            e.opType = ele[j]->opType;
                            e.dispatchHeader = packDispatchHeader(ele[j]->opId,
                                                                  static_cast<uint16_t>(bid),
                                                                  ele[j]->tileCnt,
                                                                  ele[j]->opType);
                            e.launchMeta = ele[j]->launchMeta;
                            e.dependInfo = ele[j]->dependInfo;
                            e.addr = ele[j]->addr;
                            e.mix_aiv_offset = ele[j]->mix_aiv_offset;
                            e.args_offset = ele[j]->args_offset;
                            e.tiling_offset = ele[j]->tiling_offset;
                            if (ele[j]->opType == OP_TYPE_MIX) {
                                g_lctx.groupSchedulers[tid].tryAcquireSpecificMixGroup(bid);
                                const uint16_t mixSlot = g_lctx.mixTrackers[tid].allocate(
                                    e.opId, static_cast<uint16_t>(bid), e.tileCnt,
                                    static_cast<uint16_t>(bid), vdc);
                                doLaunch(bid, e, mixSlot, 0);
                                const uint32_t vecBase = totalDim + bid * vdc;
                                for (uint32_t i = 0; i < vdc; ++i) {
                                    doLaunch(vecBase + i, e, mixSlot, static_cast<uint8_t>(i + 1));
                                }
                            } else {
                                g_lctx.groupSchedulers[tid].reserveSpecificPureCube(bid);
                                doLaunch(bid, e);
                            }
                            refreshThreadIdleFlags(tid);
                        }
                    }
                }
                PROFILE_END_L(doLaunchAIC, LOG_LEVEL_2, curTid)
            }
        }
        if ((ci.startBID < ci.endBID) && ci.pendingVec.empty() &&
            (ci.unUsedAiv != 0 || (!hasIdeAiv() && sched.hasPureVecCapacity(mk::sched::kTaskRingUsable)))) {
            drainSharedOverflow(g_lctx.overflowAiv, g_taskQueueAiv, false);
            PROFILE_BEGIN_L(dequeueRteAIV, LOG_LEVEL_2)
            uint32_t dequeueRet = rte_ring_dequeue_burst_elem(g_taskQueueAiv, (void**)(&ele[0]), sizeof(TaskEle*),
                std::max(1U, std::min(DEQUEUE_MAX, std::max(ci.unUsedAiv, 1U))), &available);
            PROFILE_END_L(dequeueRteAIV, LOG_LEVEL_2, curTid)
            PROFILE_BEGIN_L(doLaunchAIV, LOG_LEVEL_2)
            if (dequeueRet > 0) {
                for (uint32_t j = 0; j < dequeueRet; j++) {
                    if (likely(ele[j]->taskMode != MEGA_KERNEL_TASK_MODE)) {
                        PROFILE_BEGIN_L(enqueueAIV, LOG_LEVEL_2)
                        TaskEle localEle = *ele[j];
                        auto& opCtx = ctx->opCtx[localEle.opId];
                        localEle.opType = static_cast<uint8_t>(opCtx.type);
                        bool fwSkipped = false;
                        if (!tryLaunchScheduledTask(tid, localEle, mk::sched::kTaskRingUsable,
                                                    mk::sched::kTaskRingUsable, (opCtx.type == OP_TYPE_MIX), &fwSkipped)) {
                            if (fwSkipped) {
                                enqueueOrOverflow(g_taskQueueMix, g_lctx.overflowMix, &ele[j], 1);
                                continue;
                            } else if (localEle.opType == OP_TYPE_MIX) {
                                ci.pendingMix.push_back(localEle);
                            } else if (localEle.opType == OP_TYPE_CUBE) {
                                ci.pendingCube.push_back(localEle);
                            } else {
                                ci.pendingVec.push_back(localEle);
                            }
                        }
                        releasePooledTask(ele[j]);
                        PROFILE_END_L(enqueueAIV, LOG_LEVEL_2, curTid)
                    } else {
                        mk_info("kernel launch real task..........");
                        // 每个线程都拿到任务之后才启动对应数量的任务
                        kernel_launch_barrier_.wait();
                        for (uint32_t bid = ci.startBID; bid < ci.endBID; ++bid) {
                            TaskEle e;
                            e.data = ele[j]->data;
                            e.opId = ele[j]->opId;
                            e.tileCnt = ele[j]->tileCnt;
                            e.tileId = static_cast<int>(bid);
                            e.opType = ele[j]->opType;
                            e.dispatchHeader = packDispatchHeader(ele[j]->opId,
                                                                  static_cast<uint16_t>(bid),
                                                                  ele[j]->tileCnt,
                                                                  ele[j]->opType);
                            e.launchMeta = ele[j]->launchMeta;
                            e.dependInfo = ele[j]->dependInfo;
                            e.addr = ele[j]->addr;
                            e.mix_aiv_offset = ele[j]->mix_aiv_offset;
                            e.args_offset = ele[j]->args_offset;
                            e.tiling_offset = ele[j]->tiling_offset;
                            if (ele[j]->opType == OP_TYPE_MIX) {
                                g_lctx.groupSchedulers[tid].tryAcquireSpecificMixGroup(bid);
                                const uint16_t mixSlot = g_lctx.mixTrackers[tid].allocate(
                                    e.opId, static_cast<uint16_t>(bid), e.tileCnt,
                                    static_cast<uint16_t>(bid), vdc);
                                doLaunch(bid, e, mixSlot, 0);
                                const uint32_t vecBase = totalDim + bid * vdc;
                                for (uint32_t i = 0; i < vdc; ++i) {
                                    doLaunch(vecBase + i, e, mixSlot, static_cast<uint8_t>(i + 1));
                                }
                            } else {
                                g_lctx.groupSchedulers[tid].reserveSpecificPureCube(bid);
                                doLaunch(bid, e);
                            }
                            refreshThreadIdleFlags(tid);
                        }
                    }
                }
                PROFILE_END_L(doLaunchAIV, LOG_LEVEL_2, curTid)
            }
        }
    }
    PROFILE_END_L(work, LOG_LEVEL_1, curTid);
    PROFILE_BEGIN_L(quitLoop, LOG_LEVEL_1)
    TaskEle quitEle;
    quitEle.opId = QUIT_OPCODE;
    quitEle.dispatchHeader = packDispatchHeader(QUIT_OPCODE, 0, 0, 0);
    for (uint32_t bid = ci.startBID; bid < ci.endBID; ++bid) {
        if (g_lctx.launchMode != mk::sched::LaunchMode::PureAiv) {
            doLaunch(bid, quitEle);
        }
        if (g_lctx.launchMode != mk::sched::LaunchMode::PureCube) {
            const uint32_t vecBase = totalDim + bid * vdc;
            for (uint32_t sbid = 0; sbid < vdc; ++sbid) {
                doLaunch(vecBase + sbid, quitEle);
            }
        }
    }
    const uint32_t participantsPerGroup =
        (g_lctx.launchMode == mk::sched::LaunchMode::PureCube) ? 1U :
        (g_lctx.launchMode == mk::sched::LaunchMode::PureAiv) ? vdc : (1U + vdc);
    uint32_t quitCnt = 0;
    const uint32_t myCnt = (ci.endBID - ci.startBID) * participantsPerGroup;
    int64_t quitTimeoutMs = 5000;
    if (const char* envMs = std::getenv("MK_QUIT_TIMEOUT_MS")) {
        const long parsed = std::strtol(envMs, nullptr, 10);
        if (parsed > 0) {
            quitTimeoutMs = parsed;
        }
    }
    const auto quitDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(quitTimeoutMs);
    while (quitCnt < myCnt) {
        quitCnt = 0;
        for (uint32_t bid = ci.startBID; bid < ci.endBID; ++bid) {
            if (g_lctx.launchMode != mk::sched::LaunchMode::PureAiv) {
                auto* xAl = g_lctx.coreInfo[bid].al;
                if (xAl != nullptr) {
                    mk::cache::civac_range(xAl, 64);
                }
                if (xAl == nullptr ||
                    (__atomic_load_n(&xAl->dfxSts, __ATOMIC_ACQUIRE) & DFX_STS_MASK) == STAGE_QUIT) {
                    g_lctx.quitCoord.recordCoreQuitOk(bid);
                    quitCnt++;
                }
            }
            if (g_lctx.launchMode != mk::sched::LaunchMode::PureCube) {
                const uint32_t vecBase = totalDim + bid * vdc;
                for (uint32_t sbid = 0; sbid < vdc; ++sbid) {
                    const uint32_t vid = vecBase + sbid;
                    auto* vAl = g_lctx.coreInfo[vid].al;
                    if (vAl != nullptr) {
                        mk::cache::civac_range(vAl, 64);
                    }
                    if (vAl == nullptr ||
                        (__atomic_load_n(&vAl->dfxSts, __ATOMIC_ACQUIRE) & DFX_STS_MASK) == STAGE_QUIT) {
                        g_lctx.quitCoord.recordCoreQuitOk(vid);
                        quitCnt++;
                    }
                }
            }
        }
        if (quitCnt < myCnt) {
            cpu_relax();
            if (std::chrono::steady_clock::now() > quitDeadline) {
                mk_err("STAGE_QUIT timeout tid=%d (%u of %u confirmed after %lld ms); continuing coordinated exit",
                       curTid, quitCnt, myCnt, static_cast<long long>(quitTimeoutMs));
                g_lctx.quitCoord.recordError(-ETIMEDOUT);
                break;
            }
        }
    }
    mk_debug("STAGE_QUIT status check done tid=%d (%u of %u confirmed, err=%d)\n",
             curTid, quitCnt, myCnt, g_lctx.quitCoord.error());
    mb();
    PROFILE_END_L(quitLoop, LOG_LEVEL_1, curTid)
    pthread_barrier_wait(&g_barrier);
    uninitialed();
    if (ctx->profileFlags & MEGA_PROFILE_HOST_EXPORT) {
        if (ctx->profileFlags & MEGA_PROFILE_AICPU) {
            MK_ASSERT(args->profileEvents && args->profileCounts);
            const uint64_t count = std::min(
                g_cur_event_id[curTid * LONG_STRIPE],
                static_cast<unsigned long>(PROFILE_EVENTS_PER_CPU));
            const size_t offset = static_cast<size_t>(curTid) * PROFILE_SPACE;
            if (count) {
                MK_ASSERT(0 == memcpy_s(static_cast<char *>(args->profileEvents) + offset, PROFILE_SPACE,
                    static_cast<char *>(g_profile_base) + offset, count * sizeof(trace_event)));
            }
            __atomic_store_n(args->profileCounts + curTid, count, __ATOMIC_RELEASE);
        }
    } else {
        // Retain device-side export for callers using the legacy ABI/flags.
#ifdef ENABLE_PLATFORM_A3
        // A3 device-side profiling is only supported on even device IDs.
        if (g_devId.load() % kA3DeviceProfileIdStride == 0) {
#endif
            PROFILE_DUMP(curTid)
            if (ctx->profileFlags & MEGA_PROFILE_AICORE) {
                DumpAicoreProf(ctx, curTid);
            }
#ifdef ENABLE_PLATFORM_A3
        }
#endif
    }
    if (!tid) {
        const size_t coreCount = g_lctx.coreInfo.size();
        std::vector<uint8_t> acked(coreCount, 0);
        auto ackReadyCore = [&](uint32_t cid) -> int {
            auto& cleanupCore = g_lctx.coreInfo[cid];
            if (cleanupCore.al == nullptr) {
                acked[cid] = 1;
                return 0;
            }
            if (!g_lctx.quitCoord.shouldAckCore(cid)) {
                mk::cache::civac_range(cleanupCore.al, 64);
                if ((__atomic_load_n(&cleanupCore.al->dfxSts, __ATOMIC_ACQUIRE) & DFX_STS_MASK) != STAGE_QUIT) {
                    return 0;
                }
                g_lctx.quitCoord.recordCoreQuitOk(cid);
            }
            setReg32(cleanupCore.globalBlockID, REG_SPR_FAST_PATH_ENABLE, REG_SPR_FAST_PATH_CLOSE);
            mb();
            __atomic_store_n(&cleanupCore.al->dfxSts, STAGE_QUIT_ACK, __ATOMIC_RELEASE);
            mk::cache::civac_range(cleanupCore.al, 64);
            acked[cid] = 1;
            return 1;
        };

        size_t remaining = 0;
        for (uint32_t cid = 0; cid < coreCount; ++cid) {
            if (ackReadyCore(cid) == 0 && g_lctx.coreInfo[cid].al != nullptr) {
                ++remaining;
            }
        }
        // If quitLoop timed out while a straggler core was right at STAGE_QUIT,
        // poll briefly so late arrivals still receive STAGE_QUIT_ACK before exit.
        if (remaining > 0 && g_lctx.quitCoord.error() != 0) {
            constexpr uint32_t kGraceIters = 250;
            constexpr useconds_t kGraceSleepUs = 200;
            for (uint32_t iter = 0; iter < kGraceIters && remaining > 0; ++iter) {
                usleep(kGraceSleepUs);
                for (uint32_t cid = 0; cid < coreCount; ++cid) {
                    if (!acked[cid] && ackReadyCore(cid) != 0) {
                        --remaining;
                    }
                }
            }
        }

#if MEGAKERNEL_KO_ENABLE
        if (g_ko_fd >= 0) {
            close(g_ko_fd);
            g_ko_fd = -1;
        }
#endif
        pthread_barrier_destroy(&g_barrier);
    }
    return g_lctx.quitCoord.error();
}

extern "C" int loadCb(void* ctx)
{
    mk_info("loadCb start %s", (char*)ctx);
    CbLoadArgs* args = (CbLoadArgs*)ctx;
    mk_debug("loadCb: hash=%zu bufSize=%zu kernelName=%s soName=%s",
        args->hash, args->bufSize, args->kernelName, args->soName);
    std::string fn = "/tmp/" + std::to_string(args->hash) + ".so";

    // write so
    {
        int fd = open(fn.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0700);
        if (fd < 0) {
            mk_err("loadCb: failed to open %s for writing, errno=%d", fn.c_str(), errno);
            mk_debug("loadCb: FAILED to open %s, errno=%d", fn.c_str(), errno);
            return -1;
        }
        ssize_t written = write(fd, args->soBuf, args->bufSize);
        if (written < 0 || (size_t)written != args->bufSize) {
            mk_err("loadCb: write failed, written=%zd expected=%zu errno=%d", written, args->bufSize, errno);
            mk_debug("loadCb: write FAILED, written=%zd expected=%zu errno=%d", written, args->bufSize, errno);
            close(fd);
            return -1;
        }
        close(fd);
        mk_debug("loadCb: wrote %zu bytes to %s", static_cast<size_t>(written), fn.c_str());
    }
    // load func
    {
        void* hdl = dlopen(fn.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (!hdl) {
            mk_err("loadCb: dlopen(%s) failed: %s", fn.c_str(), dlerror());
            mk_debug("loadCb: dlopen(%s) FAILED: %s", fn.c_str(), dlerror());
            return -1;
        }
        void* sym = dlsym(hdl, "cbFunc");
        if (!sym) {
            mk_err("loadCb: dlsym(cbFunc) failed: %s", dlerror());
            mk_debug("loadCb: dlsym(cbFunc) FAILED: %s", dlerror());
            return -1;
        }
        g_funcMap[args->hash] = (TileCallback)sym;
        mk_debug("loadCb: loaded %s -> cbFunc", fn.c_str());
    }
    mk_info("load %s -> cbFunc", fn.c_str());
    return 0;
}

// 1. 下发第一次执行callback时的参数(数据指针)
// 2. 通知AFD service, AFD被唤醒后执行callbak
// 3. 等待最后一个callback通知所有算子结束
extern "C" void aicpu_mq_agent(void* _args)
{
    cv1_ready = false;
    cv2_ready = false;
    auto args = (AicpuCtxArgs*)_args;
    auto ctx = (AicCtx*)args->ctx;
    void* data = args->cbData;
    pushTask(data);
    mk_info("=========launch aicpu_mq_agent with data");

    {
        std::unique_lock<std::mutex> lock(mtx1);
        cv1_ready = true;
    }
    mk_info("============aicpu_mq_agent: cv1 notify afd_service==============");
    cv1.notify_all();

    {
        std::unique_lock<std::mutex> lock(mtx2);
        mk_info("=========aicpu_mq_agent cv2 waiting===================");
        cv2.wait(lock, [] { return cv2_ready == true; });
    }
    mk_info("=========aicpu_mq_agent done===================");
}

// 第一次cb 被调用时调用这个api, opcode -2
// 根据 cpudim数量下发启动任务,每个任务通过barrier同步,都到达时同时下发任务,确保每个aicore都有task执行
extern "C" int kernelLaunch(int opCode, int tileCnt, void* data)
{
    {
        std::lock_guard<std::mutex> lk(g_tasks_mtx);
        for (size_t cpuId = 0; cpuId < g_lctx.cpuDim; cpuId++) {
            TaskEle *slot = allocatePooledTask(static_cast<int>(cpuId));
            slot->opId = opCode;
            slot->tileId = 0;
            slot->tileCnt = tileCnt;
            slot->dispatchHeader = packDispatchHeader(static_cast<uint16_t>(opCode), 0,
                static_cast<uint16_t>(tileCnt), 0);
            slot->data = data;
            slot->taskMode = MEGA_KERNEL_TASK_MODE;
            slot->dependInfo = nullptr;
            slot->launchMeta = packLaunchMeta(g_lctx.opCtx[opCode].kernel_type, nullptr,
                                              g_lctx.opCtx[opCode].syncMeta, curTid);
            slot->addr = g_lctx.opCtx[opCode].addr;
            slot->mix_aiv_offset = g_lctx.opCtx[opCode].mix_aiv_offset;
            slot->args_offset = g_lctx.opCtx[opCode].args_offset;
            slot->tiling_offset = g_lctx.opCtx[opCode].tiling_offset;
            MK_ASSERT(0 == rte_ring_enqueue(g_taskQueue, static_cast<void*>(slot)));
            ++g_lctx.tileLaunchedCnt;
        }
    }
    return 0;
}

namespace {
struct BuildInfoProbeArgs {
    char kernelName[64];
    char soName[64];
    uint64_t outHbmAddr;
    uint32_t outCapacity;
    uint32_t reserved;
};

struct BuildInfoProbeResult {
    uint64_t magic;
    uint32_t version;
    uint32_t buildIdLen;
    uint8_t buildId[32];
    char buildTag[64];
    uint32_t preDispatchEnabled;
    uint32_t reserved;
};

struct PhdrSearchState {
    uintptr_t targetBase;
    uint32_t buildIdLen;
    uint8_t buildId[32];
};

int extractBuildIdCallback(struct dl_phdr_info *info, size_t size, void *data)
{
    (void)size;
    auto *state = static_cast<PhdrSearchState *>(data);
    if (static_cast<uintptr_t>(info->dlpi_addr) != state->targetBase) {
        return 0;
    }
    for (ElfW(Half) i = 0; i < info->dlpi_phnum; ++i) {
        const auto &phdr = info->dlpi_phdr[i];
        if (phdr.p_type != PT_NOTE) {
            continue;
        }
        const uint8_t *note = reinterpret_cast<const uint8_t *>(info->dlpi_addr + phdr.p_vaddr);
        const uint8_t *noteEnd = note + phdr.p_memsz;
        while (note + sizeof(ElfW(Nhdr)) <= noteEnd) {
            const auto *nhdr = reinterpret_cast<const ElfW(Nhdr) *>(note);
            const size_t nameSz = ALIGN_UP(static_cast<size_t>(nhdr->n_namesz), 4);
            const size_t descSz = ALIGN_UP(static_cast<size_t>(nhdr->n_descsz), 4);
            const uint8_t *namePtr = note + sizeof(ElfW(Nhdr));
            const uint8_t *descPtr = namePtr + nameSz;
            if (descPtr + descSz > noteEnd) {
                break;
            }
            if (nhdr->n_type == NT_GNU_BUILD_ID && nhdr->n_namesz == 4 &&
                std::memcmp(namePtr, "GNU", 4) == 0 && nhdr->n_descsz <= sizeof(state->buildId)) {
                state->buildIdLen = static_cast<uint32_t>(nhdr->n_descsz);
                std::memcpy(state->buildId, descPtr, state->buildIdLen);
                return 1;
            }
            note = descPtr + descSz;
        }
    }
    return 0;
}
} // namespace

#ifndef MK_AICPU_BUILD_TAG
#define MK_AICPU_BUILD_TAG "aicpu-runtime-unknown"
#endif

extern "C" int mkQueryBuildInfo(void *_args)
{
    if (_args == nullptr) {
        return -1;
    }
    const auto *args = static_cast<const BuildInfoProbeArgs *>(_args);
    if (args->outHbmAddr == 0 || args->outCapacity < sizeof(BuildInfoProbeResult)) {
        return -2;
    }
    auto *out = reinterpret_cast<BuildInfoProbeResult *>(static_cast<uintptr_t>(args->outHbmAddr));
    std::memset(out, 0, sizeof(BuildInfoProbeResult));
    out->magic = 0x4D4B423150303101ULL;
    out->version = 1;
#ifdef ENABLE_PRE_DISPATCH
    out->preDispatchEnabled = 1;
#else
    out->preDispatchEnabled = 0;
#endif
    std::snprintf(out->buildTag, sizeof(out->buildTag), "%s", MK_AICPU_BUILD_TAG);

    Dl_info dlinfo{};
    if (dladdr(reinterpret_cast<const void *>(&mkQueryBuildInfo), &dlinfo) != 0 && dlinfo.dli_fbase != nullptr) {
        PhdrSearchState state{};
        state.targetBase = reinterpret_cast<uintptr_t>(dlinfo.dli_fbase);
        dl_iterate_phdr(extractBuildIdCallback, &state);
        out->buildIdLen = state.buildIdLen;
        if (state.buildIdLen > 0) {
            std::memcpy(out->buildId, state.buildId, state.buildIdLen);
        }
    }
    mk::cache::civac_range(out, sizeof(BuildInfoProbeResult));
    return 0;
}

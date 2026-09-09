#include <stdio.h>
#include <condition_variable>
#include <atomic>
#include <queue>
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

uint64_t rdtsc_resolution_hz = 0;
void* g_profile_base = nullptr;
unsigned long int g_cur_event_id[MAX_CPU_DIM * LONG_STRIPE] = {0};
int g_cpu_dim = 0;
bool g_aicore_profile_file_initialized[MAX_CPU_DIM] = {false};
bool g_profile_enabled = false;
int g_profile_filter_level = LOG_LEVEL_0;
PreloadTaskInfo g_preload_tileinfo[MAX_CPU_DIM];
#if MEGAKERNEL_KO_ENABLE
const char *g_ko_filename = "/dev/aic-pt";
#endif
struct alignas(64) bool_aligned64 {
    bool value;
};
bool_aligned64 g_thread_has_ide_aic[MAX_CPU_DIM] = {true};
bool_aligned64 g_thread_has_ide_aiv[MAX_CPU_DIM] = {true};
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
    sprintf_s(filename, sizeof(filename), "/var/log/npu/hisi_logs/raw_profile_%d.data", cpuid);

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
        fprintf(fp, "%c %s %s %d %d %llu %llu\n", te->phase, te->cat, te->name, te->pid, te->tid, te->ts, te->dur);
        te++;
    }
    fclose(fp);
}
struct __attribute__((aligned(64)))  PreloadInfo {
    int opId;
    int tileId;
    int* scoreboardPtr;

    PreloadInfo() = default;
    PreloadInfo(int o, int t, int* s): opId(o), tileId(t), scoreboardPtr(s){};
};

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

    std::string device_log_path = "/var/log/npu/hisi_logs/mega_pk_log.log";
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
struct rte_ring* g_taskPrefetchQueueAic;
struct rte_ring* g_taskPrefetchQueueAiv;
// Tasks published to the shared AIC queue but not yet issued.  This lets
// callback-generated work preserve FIFO order with an older producer tail.
std::atomic<uint32_t> g_taskQueueAicPending{0};
typedef size_t aligned_size_t_64;
struct AicpuLocal {
    struct CoreInfo {
        uint16_t threadID;
        uint16_t blockID;
        uint16_t coreID;
        uint16_t subBlockID;
        uint16_t globalBlockID;
        void* regBase;
        AicLocal* al;
        uint64_t finishedIdx; // lastDMB;  //DATA_MAIN_BASE(lastDBM) >= COND >= finishedIdx;
        // ringConsumedIdx 跟踪 AICore 实际从 ring 读取的 tile 数（对应 aicore.cpp 的 ringIdx）。
        // 预通知模式下每个 tile 有 2 次 setCond，finishedIdx 跟踪 setCond 次数会达到 tile 数的 2 倍，
        // 不能再直接用于索引 ring。ringConsumedIdx 只在真完成时推进，保证与 ring 写入位置同步。
        uint64_t ringConsumedIdx;
        // preNotifyPending: 已收到预通知 setCond 但尚未收到真完成 setCond 的 tile 数。
        // 用于 checkComplete 区分预通知和真完成：预通知 setCond 时 ++，真完成 setCond 时 --。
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
        uint64_t cubeIdleBitmap;  // bit=1 表示该 AIC(cube) 核空闲，bit = cid - cubeBitIdxBase
        uint64_t vecIdleBitmap;   // bit=1 表示该 AIV(vec) 核空闲，bit = cid - vecBitIdxBase
        uint32_t cubeBitIdxBase;  // = startBID
        uint32_t vecBitIdxBase;   // = blockDim + startBID * vdc
        std::vector<PreloadInfo> readyInfo;
    };
    int32_t cpuDim, blockDim;
    // aivCnt divide by aicCnt
    int32_t vdc;
    struct OpCtx* opCtx;
    std::vector<CoreInfo> coreInfo;  // 0-blockDim:cube ;blockDim-blockDim*3:vec
    std::vector<uint16_t> fastCoreInfo_RunningTaskCnt; // increase cache hit rate
    std::vector<uint32_t> preloadFlags;
    std::vector<ThreadInfo> tInfo;

    std::atomic<long> tileLaunchedCnt __attribute__((aligned(128)));
    std::atomic<long> tileFinishedCnt __attribute__((aligned(128)));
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
    if (cid > g_lctx.blockDim) {
        cat = "aiv_op";
    }
    for (int i = 0; i < metric->taskCount; ++i) {
        volatile TaskStat* stat = &(metric->tasks[i]);
        std::string name = std::to_string(stat->opId) + "_" + std::to_string(stat->tileId);
        fprintf(fp, "%c %s %s %d %d %llu %llu\n", 'X', cat.c_str(), name.c_str(), 5678, cid, stat->execStart,
                stat->execEnd - stat->execStart);
    }
    return 0;
}

int DumpAicoreProf(AicCtx* ctx, int tid)
{
    char filename[256];
    sprintf(filename, "/var/log/npu/hisi_logs/raw_profile_aicore_%d.data", tid);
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
    for (int cid = ci.startBID; cid < ci.endBID; ++cid) {
        DumpTaskProf(ctx, cid, fp);
        for (int vid = 0; vid < g_lctx.vdc; ++vid) {
            DumpTaskProf(ctx, g_lctx.blockDim + cid * g_lctx.vdc + vid, fp);
        }
    }
    fclose(fp);
    return 0;
}

uint16_t getThreadIDByBlockId(uint16_t blockId, int totalDim, int vdc, int totalThread)
{
    uint16_t threadId = 0;
    uint16_t coreNum = (totalDim + totalThread - 1) / totalThread;

    if (blockId < totalDim) {
        threadId = blockId / coreNum;
    } else {
        threadId = (blockId - totalDim) / (coreNum * vdc);
    }
    return threadId;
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

void handShakeAic(AicCtx* ctx, int totalDim, int totalThread)
{
    const int vdc = g_lctx.vdc;
    const int totalHSCnt = totalDim + totalDim * vdc;
    const int totalCnt = ctx->aivCnt + ctx->aicCnt;
    g_lctx.coreInfo.resize(totalHSCnt);
    g_lctx.fastCoreInfo_RunningTaskCnt.resize(totalHSCnt);
    g_lctx.preloadFlags.resize(totalHSCnt);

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
    //handshake aic
    int HSCnt = 0;
    mk_info("start handshake, totalHSCnt %d, totalCnt %d", totalHSCnt, totalCnt);
    set_aic_id_arg arg;
    for (; HSCnt < totalHSCnt;) {
        for (int i = 0; i < totalCnt; i++) {
            auto& x = al[i];
            uint32_t dfxVal;
            if (((dfxVal = __atomic_load_n(&x.dfxSts, __ATOMIC_RELAXED)) & DFX_STS_MASK) == STAGE_START) {
                mk_info("NUM %d  handShake %s BID %d CID %d SBID %d GID %d at idx %d", HSCnt,
                       (dfxVal & DFX_AIV_FLAG) ? "AIV" : "AIC", (int)x.blockID, (int)x.coreID, (int)x.subBlockID,
                       (int)x.globalBlockID, i);
                auto& ci = g_lctx.coreInfo[x.globalBlockID];
                ci.threadID = getThreadIDByBlockId(x.globalBlockID, totalDim, vdc, totalThread);
                ci.blockID = x.blockID;
                ci.coreID = x.coreID & 0xFF;
                ci.subBlockID = x.subBlockID;
                ci.globalBlockID = x.globalBlockID;
                g_lctx.fastCoreInfo_RunningTaskCnt[x.globalBlockID] = 0;
                ci.finishedIdx = 0;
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
                if (dfxVal & DFX_AIV_FLAG) {
                    MK_ASSERT(ci.globalBlockID >= totalDim && ci.globalBlockID < totalHSCnt);
                }
                ci.regBase = getRegBase(!!(dfxVal & DFX_AIC_FLAG), ci.coreID);
                ci.al = &al[i];
#ifdef ENABLE_PLATFORM_A3
                setReg32(ci.globalBlockID, REG_SPR_FAST_PATH_ENABLE, REG_SPR_FAST_PATH_OPEN, true,
                         REG_SPR_FAST_PATH_CLOSE);
#endif
#ifdef ENABLE_PLATFORM_A3
                ci.regHighValue = getDataBaseHighValue(x.globalBlockID, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG);
                setRegStnpLow(ci.globalBlockID, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG, 0);
#elif ENABLE_PLATFORM_A5
                setReg(ci.globalBlockID, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG, 0);
#endif
                //setReg(ci.globalBlockID, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG, 0x343);
#if MEGAKERNEL_KO_ENABLE
                setReg32(ci.globalBlockID, REG_SPR_FAST_PATH_ENABLE, REG_SPR_FAST_PATH_CLOSE);
#endif
                mb();
                /*
                 * issue遗留：cache冲突问题，会带来哪些未知BUG？
                 */
                __atomic_store_n(&x.dfxSts, STAGE_AICPU_HS, __ATOMIC_RELAXED);
                ++HSCnt;
            }
        }
    }
    mk_info("handshake done");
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

    // A MIX tile must run on one AIC together with all AIV sub-cores that are
    // physically paired with it.  Selecting from cubeIdleBitmap alone can
    // therefore choose an idle AIC whose paired AIVs are busy with standalone
    // vector work.  The AIC half then starts early and waits for its AIV half.
    // Score the complete physical core group instead: prefer a wholly idle
    // group, otherwise minimize its worst queue depth and then its total load.
    if (type == OP_TYPE_MIX) {
        const int32_t startId = static_cast<int32_t>(ti.startBID);
        const int32_t endId = static_cast<int32_t>(ti.endBID);
        const int32_t range = endId - startId;
        if (range <= 0) {
            return startId;
        }

        int32_t robinOffset = 0;
        if (lastBID >= static_cast<uint32_t>(startId) &&
            lastBID < static_cast<uint32_t>(endId)) {
            robinOffset = static_cast<int32_t>(lastBID) - startId + 1;
            if (robinOffset >= range) {
                robinOffset -= range;
            }
        }

        const auto* fastCnt = g_lctx.fastCoreInfo_RunningTaskCnt.data();
        const int32_t blockDim = g_lctx.blockDim;
        const int32_t vdc = g_lctx.vdc;
        int32_t bestId = startId + robinOffset;
        uint32_t bestMaxLoad = UINT32_MAX;
        uint32_t bestTotalLoad = UINT32_MAX;

        for (int32_t i = 0; i < range; ++i) {
            int32_t off = robinOffset + i;
            if (off >= range) {
                off -= range;
            }
            const int32_t cid = startId + off;
            uint32_t maxLoad = fastCnt[cid];
            uint32_t totalLoad = fastCnt[cid];
            const int32_t vecBase = blockDim + cid * vdc;
            for (int32_t j = 0; j < vdc; ++j) {
                const uint32_t load = fastCnt[vecBase + j];
                maxLoad = std::max(maxLoad, load);
                totalLoad += load;
            }

            if (maxLoad == 0) {
                lastBID = static_cast<uint32_t>(cid);
                return cid;
            }
            if (maxLoad < bestMaxLoad ||
                (maxLoad == bestMaxLoad && totalLoad < bestTotalLoad)) {
                bestId = cid;
                bestMaxLoad = maxLoad;
                bestTotalLoad = totalLoad;
            }
        }

        lastBID = static_cast<uint32_t>(bestId);
        return bestId;
    }

    // 快路径：存在空闲核，直接 ctz 定位（O(1)）
    if (type == OP_TYPE_VEC) {
        const uint64_t bm = ti.vecIdleBitmap;
        if (bm) {
            const int32_t cid = static_cast<int32_t>(ti.vecBitIdxBase) + __builtin_ctzll(bm);
            lastBID = cid;
            return cid;
        }
    } else {
        const uint64_t bm = ti.cubeIdleBitmap;
        if (bm) {
            const int32_t cid = static_cast<int32_t>(ti.cubeBitIdxBase) + __builtin_ctzll(bm);
            lastBID = cid;
            return cid;
        }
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
    uint64_t idleBm;
    uint32_t bitIdxBase;
    if (type == OP_TYPE_VEC) {
        const int32_t blockDim = g_lctx.blockDim;
        const int32_t vdc = g_lctx.vdc;
        startId = blockDim + ti.startBID * vdc;
        endId = blockDim + ti.endBID * vdc;
        idleBm = ti.vecIdleBitmap;
        bitIdxBase = ti.vecBitIdxBase;
    } else {
        idleBm = ti.cubeIdleBitmap;
        bitIdxBase = ti.cubeBitIdxBase;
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
    const int32_t bitIdxBase32 = static_cast<int32_t>(bitIdxBase);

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
        // 快路径：本批次仍有未分配的空闲核 → ctz 定位（O(1)），语义同单核版。
        // 用本地 idleBm 副本逐位清除，避免同一批次内重复命中同一空闲核。
        if (idleBm) {
            const int32_t bit = __builtin_ctzll(idleBm);
            idleBm &= (idleBm - 1);
            const int32_t cid = bitIdxBase32 + bit;
            localExtra[cid - startId] = 1;  // 占用该核唯一空闲槽：本批次 0→1
            outCids[emitted++] = static_cast<uint32_t>(cid);
            newLastBID = static_cast<uint32_t>(cid);
            // 游标跟随命中核前进，保持与"连续调用单核版"一致的 round-robin 连续性。
            robinOffset = (cid - startId) + 1;
            if (robinOffset >= range) {
                robinOffset -= range;
            }
            continue;
        }
        // 慢路径：空闲核已耗尽，从 robinOffset 起扫描 [startId,endId)，
        // 取 (fastCnt[id] + localExtra[off]) 最小者；命中后 localExtra++ 实现批次内水填充。
        // 扫描与回绕减法（替代 % range）与 getCIDToLaunch 完全一致。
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
static inline int doLaunch(uint32_t cid, const TaskEle& ele)
{
    mk_debug("doLaunch: cid=%u opId=%u tileId=%u tileCnt=%u", cid, static_cast<unsigned int>(ele.opId),
        static_cast<unsigned int>(ele.tileId), static_cast<unsigned int>(ele.tileCnt));
    PROFILE_BEGIN_L(writeTask, LOG_LEVEL_2)
    auto& ci = g_lctx.coreInfo[cid];
    // threadID 与后续计数器在同一 cacheline 内，先取到寄存器避免下面 g_thread_has_ide_* 再次从结构体加载 ci.threadID。
    const uint16_t threadID = ci.threadID;
    g_lctx.fastCoreInfo_RunningTaskCnt[cid]++;

    auto& tInfo = g_lctx.tInfo[threadID];  // ci.threadID
    tInfo.threadTileLaunchCnt++;
    // coreInfo 按 globalBlockID 索引（handShakeAic 中 ci.globalBlockID = cid），故 cid 即 globalBlockID。
    // 直接用寄存器中的 cid 与 blockDim 比较，省去对 ci.globalBlockID 的结构体字段加载。
    const bool isAic = (cid < g_lctx.blockDim);
    if (g_lctx.fastCoreInfo_RunningTaskCnt[cid] == 1) {
        if (isAic) {
            tInfo.cubeIdleBitmap &= ~(1ULL << (cid - tInfo.cubeBitIdxBase));
            if (--tInfo.unUsedAic == 0) {
                g_thread_has_ide_aic[threadID].value = false;
            }
        } else {
            tInfo.vecIdleBitmap &= ~(1ULL << (cid - tInfo.vecBitIdxBase));
            if (--tInfo.unUsedAiv == 0) {
                g_thread_has_ide_aiv[threadID].value = false;
            }
        }
    }

    if (isAic) {
        tInfo.runningAic++;
    } else {
        tInfo.runningAiv++;
    }
#ifdef LOAD_BALANCE
    MK_ASSERT(ci.lastDMB - ci.ringConsumedIdx < TASK_RING_SIZE);
#else
    MK_ASSERT(ci.lastDMB - ci.finishedIdx < TASK_RING_SIZE);
#endif
    const int idx = ci.lastDMB & (TASK_RING_SIZE - 1);
    TaskEle* const tgt = &ci.al->ring[idx];
    *tgt = ele;
    uint64_t cl = ALIGN_DOWN(reinterpret_cast<uint64_t>(tgt), 64);
    asm volatile("dc civac, %[ptr]" : : [ptr] "r"(cl) : "memory");
    PROFILE_END_L(writeTask, LOG_LEVEL_2, curTid)

    PROFILE_BEGIN_L(updateDMB, LOG_LEVEL_2)
#ifdef ENABLE_PLATFORM_A3
    setRegStnpLow(ci, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG, ++ci.lastDMB);
#elif ENABLE_PLATFORM_A5
    setReg(ci.globalBlockID, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG, ++ci.lastDMB);
#endif

    PROFILE_END_L(updateDMB, LOG_LEVEL_2, curTid)
    return 0;
}

alignas(64) aligned_size_t_64 g_index[MAX_CPU_DIM];

TaskEle g_tasks[MEGA_KERNEL_TASK_SIZE * MAX_CPU_DIM];
std::mutex g_tasks_mtx;

#if defined(ENABLE_PLATFORM_A3)
#define LAZY_SIZE_MAX 16
#define LAZY_AIC_ENQUEUE_MIN 10
#define LAZY_AIV_ENQUEUE_MIN 12
#elif defined(ENABLE_PLATFORM_A5)
#define LAZY_SIZE_MAX 64
#define LAZY_AIC_ENQUEUE_MIN 24
#define LAZY_AIV_ENQUEUE_MIN 48
#else
#define LAZY_SIZE_MAX 48
#define LAZY_AIC_ENQUEUE_MIN 24
#define LAZY_AIV_ENQUEUE_MIN 48
#endif

struct __attribute__((aligned(64))) LazyTileInfo {
    std::vector<TaskEle*> indexAic;
    std::vector<TaskEle*> indexAiv;
    unsigned int mixCnts;
};
std::vector<LazyTileInfo> g_lazyTileInfo;

static void lazyEnqueAivTiles(uint16_t tid)
{
    auto& ci = g_lctx.tInfo[tid];
    auto& lazy = g_lazyTileInfo[tid];
    const auto aivCnt = lazy.indexAiv.size();
    g_lctx.tileLaunchedCnt.fetch_add(aivCnt, std::memory_order_relaxed);

    uint32_t freeSpace;
    if (ci.unUsedAiv < aivCnt) {
        MK_ASSERT((aivCnt - ci.unUsedAiv) ==
            rte_ring_enqueue_burst_elem(
                g_taskQueueAiv, static_cast<const void*>(lazy.indexAiv.data() + ci.unUsedAiv),
                sizeof(uint64_t), aivCnt - ci.unUsedAiv, &freeSpace));
    }

    int doCnt = std::min<size_t>(static_cast<size_t>(ci.unUsedAiv), aivCnt);
    // 批量获取 CID：doCnt 已知且均为 VEC 类型，一次水填充分配代替逐次 getCIDToLaunch。
    // doCnt <= unUsedAiv <= cubeRange*2 <= 72，缓冲区 128 足够覆盖（越界由下方回退分支兜底）。
    uint32_t cids[128];
    int32_t cidCnt = getCIDBatchToLaunch(tid, OP_TYPE_VEC, doCnt, cids);
    for (int i = 0; i < cidCnt; ++i) {
        doLaunch(cids[i], *lazy.indexAiv[i]);
    }

    lazy.indexAiv.clear();
}

static void lazyEnqueAicTiles(uint16_t tid)
{
    auto& ci = g_lctx.tInfo[tid];
    auto& lazy = g_lazyTileInfo[tid];
    const uint32_t vdc = static_cast<uint32_t>(g_lctx.vdc);
    const uint32_t blockDim = static_cast<uint32_t>(g_lctx.blockDim);
    const auto aicCnt = lazy.indexAic.size();
    g_lctx.tileLaunchedCnt.fetch_add(aicCnt + lazy.mixCnts * vdc, std::memory_order_relaxed);

    // If an older wave is still shared, append this complete batch behind it.
    // Direct-launching a newer consumer here lets it overtake producer tiles
    // already waiting in g_taskQueueAic.
    const bool olderTasksPending =
        g_taskQueueAicPending.load(std::memory_order_acquire) != 0;
    const size_t directCnt = olderTasksPending
        ? 0
        : std::min<size_t>(static_cast<size_t>(ci.unUsedAic), aicCnt);
    const size_t queuedCnt = aicCnt - directCnt;

    uint32_t freeSpace;
    if (queuedCnt > 0) {
        // Reserve the pending count before publishing into the MP ring so a
        // concurrent consumer cannot decrement an unreserved entry.
        g_taskQueueAicPending.fetch_add(
            static_cast<uint32_t>(queuedCnt), std::memory_order_release);
        MK_ASSERT(queuedCnt ==
            rte_ring_enqueue_burst_elem(
                g_taskQueueAic, static_cast<const void*>(lazy.indexAic.data() + directCnt),
                sizeof(uint64_t), queuedCnt, &freeSpace));
    }

    int doCnt = static_cast<int>(directCnt);
    // 批量获取 CID：doCnt 已知且 CUBE/MIX 共用 cube 核区间，一次水填充分配代替逐次 getCIDToLaunch。
    // doCnt <= unUsedAic <= cubeRange <= 36，缓冲区 128 足够覆盖（越界由下方回退分支兜底）。
	//PROFILE_BEGIN_L(getCIDBatchToLaunch, LOG_LEVEL_0)
    uint32_t cids[128];
    bool hasMix = false;
    for (int i = 0; i < doCnt; ++i) {
        if (lazy.indexAic[i]->opType == OP_TYPE_MIX) {
            hasMix = true;
            break;
        }
    }
    int32_t cidCnt = doCnt;
    if (hasMix) {
        // MIX selection depends on the load of the AIC and all of its paired
        // AIVs. Select and reserve each group immediately through doLaunch;
        // a cube-only batch can keep using the cheaper water-filling helper.
        for (int i = 0; i < doCnt; ++i) {
            cids[i] = getCIDToLaunch(tid, lazy.indexAic[i]->opType);
            doLaunch(cids[i], *lazy.indexAic[i]);
            if (lazy.indexAic[i]->opType == OP_TYPE_MIX) {
                const uint32_t vecBase = blockDim + cids[i] * vdc;
                for (uint32_t j = 0; j < vdc; ++j) {
                    doLaunch(vecBase + j, *lazy.indexAic[i]);
                }
            }
        }
    } else {
        cidCnt = getCIDBatchToLaunch(tid, OP_TYPE_CUBE, doCnt, cids);
    }
	//PROFILE_END_L(getCIDBatchToLaunch, LOG_LEVEL_0, curTid);

	//PROFILE_BEGIN_L(mixLaunchLoop, LOG_LEVEL_0)
    if (!hasMix) {
        for (int i = 0; i < cidCnt; ++i) {
            doLaunch(cids[i], *lazy.indexAic[i]);
        }
    }
	//PROFILE_END_L(mixLaunchLoop, LOG_LEVEL_0, curTid);

    lazy.indexAic.clear();
    lazy.mixCnts = 0;
}

static void handleVecPreLaunch(uint16_t tid)
{
    size_t offset = MEGA_KERNEL_TASK_SIZE * tid;
    size_t index = offset + ((g_index[tid]++) & (MEGA_KERNEL_TASK_SIZE - 1));
    auto& preload = g_preload_tileinfo[tid];
    auto& lazy = g_lazyTileInfo[tid];
    if (preload.tileId == -1) {
        g_lctx.tileLaunchedCnt.fetch_add(preload.tileCnt, std::memory_order_relaxed);
        const uint16_t opId = preload.opId;
        const uint16_t tileCnt = preload.tileCnt;
        int* const sbBase = static_cast<int*>(preload.scoreboardBasePtr);
        const uint32_t baseIndex = preload.baseIndex;
        for (int tileId = 0; tileId < tileCnt; ++tileId) {
            TaskEle& t = g_tasks[index];
            t.opId = opId;
            t.tileId = static_cast<uint16_t>(tileId);
            t.tileCnt = tileCnt;
            t.taskMode = 0;
            t.data = nullptr;
            t.opType = static_cast<uint8_t>(OP_TYPE_VEC);
            t.dependInfo = nullptr;
            lazy.indexAiv.push_back(&t);
            index = offset + ((g_index[tid]++) & (MEGA_KERNEL_TASK_SIZE - 1));
        }
        uint32_t freeSpace;
        MK_ASSERT(tileCnt == rte_ring_enqueue_burst_elem(
            g_taskPrefetchQueueAiv, static_cast<const void*>(lazy.indexAiv.data()),
            sizeof(uint64_t), tileCnt, &freeSpace));
        lazy.indexAiv.clear();
    } else {
        TaskEle& t = g_tasks[index];
        t.opId = preload.opId;
        t.tileId = preload.tileId;
        t.tileCnt = preload.tileCnt;
        t.taskMode = 0;
        t.data = nullptr;
        t.opType = static_cast<uint8_t>(OP_TYPE_VEC);
        t.dependInfo = nullptr;
        ++g_lctx.tileLaunchedCnt;
        MK_ASSERT(0 == rte_ring_enqueue(g_taskPrefetchQueueAiv, static_cast<void*>(&t)));
    }
    preload.valid = OLD_PRELOAD_INFO;
}

static void handleNonVecPreLaunch(uint16_t tid)
{
    size_t offset = MEGA_KERNEL_TASK_SIZE * tid;
    size_t index = offset + ((g_index[tid]++) & (MEGA_KERNEL_TASK_SIZE - 1));
    auto& preload = g_preload_tileinfo[tid];
    auto& lazy = g_lazyTileInfo[tid];
    const int32_t vdc = g_lctx.vdc;
    const uint32_t opType = g_lctx.opCtx[preload.opId].type;
    const int isMix = (opType == OP_TYPE_MIX);
    if (preload.tileId == -1) {
        const uint16_t tileCnt = preload.tileCnt;
        g_lctx.tileLaunchedCnt.fetch_add(tileCnt + isMix * tileCnt * vdc, std::memory_order_relaxed);
        const uint16_t opId = preload.opId;
        int* const sbBase = static_cast<int*>(preload.scoreboardBasePtr);
        const uint32_t baseIndex = preload.baseIndex;
        for (int tileId = 0; tileId < tileCnt; ++tileId) {
            TaskEle& t = g_tasks[index];
            t.opId = opId;
            t.tileId = static_cast<uint16_t>(tileId);
            t.tileCnt = tileCnt;
            t.data = nullptr;
            t.taskMode = 0;
            t.opType = static_cast<uint8_t>(opType);
            t.dependInfo = nullptr;
            lazy.indexAic.push_back(&t);
            index = offset + ((g_index[tid]++) & (MEGA_KERNEL_TASK_SIZE - 1));
        }
        uint32_t freeSpace;
        MK_ASSERT(tileCnt == rte_ring_enqueue_burst_elem(
            g_taskPrefetchQueueAic, static_cast<const void*>(lazy.indexAic.data()),
            sizeof(uint64_t), tileCnt, &freeSpace));
        lazy.indexAic.clear();
    } else {
        g_lctx.tileLaunchedCnt.fetch_add(1 + isMix * vdc, std::memory_order_relaxed);
        TaskEle& t = g_tasks[index];
        t.opId = preload.opId;
        t.tileId = preload.tileId;
        t.tileCnt = preload.tileCnt;
        t.taskMode = 0;
        t.data = nullptr;
        t.opType = static_cast<uint8_t>(opType);
        t.dependInfo = nullptr;
        MK_ASSERT(0 == rte_ring_enqueue(g_taskPrefetchQueueAic, static_cast<void*>(&t)));
    }
    preload.valid = OLD_PRELOAD_INFO;
}

void lazyTileEnque(uint16_t tid, bool isAiv)
{
    auto& lazy = g_lazyTileInfo[tid];
    if (isAiv) {
        if (!lazy.indexAiv.empty()) {
            lazyEnqueAivTiles(tid);
        }
    } else {
        if (!lazy.indexAic.empty()) {
            lazyEnqueAicTiles(tid);
        }
    }
    auto& preload = g_preload_tileinfo[tid];
    if (preload.valid == NEW_PRELOAD_INFO) {
        bool isVecOp = g_lctx.opCtx[preload.opId].type == OP_TYPE_VEC;
        if (isVecOp) {
            handleVecPreLaunch(tid);
        } else {
            handleNonVecPreLaunch(tid);
        }
    }
}

// 使用MIX_COUNTER_SIZE个计数器，
// 根据算子opid和tileid计算 hindex = (opId << OP_ID_SHIFT_BITS) + tileId，
// MIX_COUNTER_SIZE=2097152(2^21), OP_ID_SHIFT_BITS=8 → 8192个op槽位, 每槽256个tile
// 保证opId < 8192且tileId < 256时无hash冲突
#define MIX_COUNTER_SIZE 2097152
#define OP_ID_SHIFT_BITS 8
uint8_t g_mix_counter[MIX_COUNTER_SIZE] = {0};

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
    // through lazyTileLaunch().  Flush both per-thread lazy queues just like
    // the normal completion-callback path; otherwise a sub-threshold tail can
    // remain buffered forever with no running task left to trigger a flush.
    lazyTileEnque(curTid, true);
    lazyTileEnque(curTid, false);
    PROFILE_END_L(handleDispatchedTasks, LOG_LEVEL_3, curTid)
}

void processTaskBatch(TileCallback cb, void* cbCtx, std::tuple<int, int, std::vector<int>>& lastCb,
    int threadID, const TaskEle& task)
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
        lazyTileEnque(threadID, true);
        lazyTileEnque(threadID, false);
        lastTileIds.clear();
    }

    lastOpId = task.opId;
    lastTileCnt = task.tileCnt;
    lastTileIds.push_back(task.tileId);
}

uint64_t checkComplete(int cid, TileCallback cb, void* cbCtx, std::tuple<int, int, std::vector<int>>& lastCb)
{
    auto& ci = g_lctx.coreInfo[cid];
    if (likely(g_lctx.fastCoreInfo_RunningTaskCnt[cid] == 0)) {
        return 0;
    }

    PROFILE_BEGIN_L(readCond, LOG_LEVEL_2)
    uint64_t cond = *reinterpret_cast<volatile uint64_t*>(reinterpret_cast<char*>(ci.regBase) + SOC_AIC_SC_REG_COND_SPR_0_REG);
    PROFILE_END_L(readCond, LOG_LEVEL_2, curTid)
    if (cond == ci.finishedIdx) {
        return 0;
    } else if (cond < ci.finishedIdx) {
        mk_err("ERROR: checkComplete cond < ci.finishedIdx, cond=%d, curTid=%d cid=%d, cond=%d, ci.finishedIdx=%d\n", curTid, cid, cond, ci.finishedIdx);
        return 0;
    }
    mk_debug("checkComplete: curTid=%d cid=%d cond=%d ci.finishedIdx=%d\n", curTid, cid, cond, ci.finishedIdx);

    const int32_t blockDim = g_lctx.blockDim;
    const int32_t mixDone = 1 + g_lctx.vdc;

#ifdef LOAD_BALANCE
    // 遍历 setCond，用 ringConsumedIdx 索引 ring：
    // 预通知模式的 tile 有 2 次 setCond（预通知 + 真完成）：
    //   - 第 1 次（预通知）: 触发回调以提前调度下游，推进 ringConsumedIdx，但不计入 realCompletedTiles
    //   - 第 2 次（真完成）: 不触发回调，仅消耗 runningTaskCnt 使其归零
    // 非预通知模式 1 次 setCond 即真完成，触发回调。
    uint64_t realCompletedTiles = 0;
    uint64_t callbackTriggered = 0;
    PROFILE_BEGIN_L(getTileTask, LOG_LEVEL_2)
    for (uint64_t i = ci.finishedIdx; i < cond; ++i) {
        // preNotifyPending == 1: 当前 setCond 是预通知 tile 的真完成，ringConsumedIdx 已在预通知时推进，
        // 不能再读 ring（否则会读到下一个尚未 doLaunch 的位置）
        if (ci.preNotifyPending == 1) {
            ci.preNotifyPending = 0;
            realCompletedTiles++;
            continue;
        }
        size_t idx = static_cast<size_t>(ci.ringConsumedIdx & (TASK_RING_SIZE - 1));
        const auto& task = ci.al->ring[idx];
        bool isPreDispatch = (task.dependInfo != nullptr) && (task.dependInfo->nextTileSkipPreDispatch == 0);
        if (isPreDispatch) {
            // 预通知 setCond: 触发回调提前调度下游，但不代表 tile 真完成
            ci.preNotifyPending = 1;
            ci.ringConsumedIdx++;
            callbackTriggered++;
            if (task.opType != OP_TYPE_MIX) {
                processTaskBatch(cb, cbCtx, lastCb, ci.threadID, task);
            } else {
                uint16_t hindex = (task.opId << OP_ID_SHIFT_BITS) + task.tileId;
                g_mix_counter[hindex]++;
                if (g_mix_counter[hindex] == mixDone) {
                    g_mix_counter[hindex] = 0;
                    processTaskBatch(cb, cbCtx, lastCb, ci.threadID, task);
                }
            }
            continue;
        }
        // 非预通知模式: 1 次 setCond 即真完成
        ci.ringConsumedIdx++;
        realCompletedTiles++;
        callbackTriggered++;
        mk_info("checkComplete: curTid=%d cid=%d opId: %d, tileId: %d\n", curTid, cid, task.opId, task.tileId);
        if (task.opType != OP_TYPE_MIX) {
            processTaskBatch(cb, cbCtx, lastCb, ci.threadID, task);
        } else {
            uint32_t hindex = (static_cast<uint32_t>(task.opId) << OP_ID_SHIFT_BITS) + task.tileId;
            g_mix_counter[hindex]++;
            if (g_mix_counter[hindex] == mixDone) {
                g_mix_counter[hindex] = 0;
                processTaskBatch(cb, cbCtx, lastCb, ci.threadID, task);
            }
        }
    }
    PROFILE_END_L(getTileTask, LOG_LEVEL_2, curTid)

    auto& tInfo = g_lctx.tInfo[ci.threadID];
    const uint64_t finishCnt = realCompletedTiles;
    const bool isAic = (cid < blockDim);
    g_lctx.fastCoreInfo_RunningTaskCnt[cid] -= static_cast<uint16_t>(finishCnt);
    if (g_lctx.fastCoreInfo_RunningTaskCnt[cid] == 0) {
        if (isAic) {
            tInfo.cubeIdleBitmap |= (1ULL << (cid - tInfo.cubeBitIdxBase));
            if (tInfo.unUsedAic++ == 0) {
                g_thread_has_ide_aic[ci.threadID].value = true;
            }
        } else {
            tInfo.vecIdleBitmap |= (1ULL << (cid - tInfo.vecBitIdxBase));
            if (tInfo.unUsedAiv++ == 0) {
                g_thread_has_ide_aiv[ci.threadID].value = true;
            }
        }
    }
    const uint32_t finish = static_cast<uint32_t>(finishCnt);
    uint32_t& running = isAic ? tInfo.runningAic : tInfo.runningAiv;
    if (running >= finish) {
        running -= finish;
    } else if (isAic) {
        mk_err("ERROR: checkComplete tInfo.runningAic < finishCnt, curTid=%d, cid=%d, tInfo.runningAic=%d, finishCnt=%d, cond=%d, ci.finishedIdx=%d\n",
            curTid, cid, tInfo.runningAic, finishCnt, cond, ci.finishedIdx);
    } else {
        mk_err("ERROR: checkComplete tInfo.runningAiv < finishCnt, curTid=%d, cid=%d, tInfo.runningAiv=%d, finishCnt=%d, cond=%d, ci.finishedIdx=%d\n",
            curTid, cid, tInfo.runningAiv, finishCnt, cond, ci.finishedIdx);
    }

    PROFILE_BEGIN_L(updateCheckCtx, LOG_LEVEL_2)
    tInfo.threadTileFinishCnt += realCompletedTiles;
    ci.finishedIdx = cond;
    PROFILE_END_L(updateCheckCtx, LOG_LEVEL_2, curTid)
    // 返回触发回调的次数（预通知 + 真完成），调用方据此决定是否执行 cb 和 lazyTileEnque
    return callbackTriggered;
#else
    auto& tInfo = g_lctx.tInfo[ci.threadID];
    uint64_t finishCnt = cond - ci.finishedIdx;
    g_lctx.fastCoreInfo_RunningTaskCnt[cid] -= static_cast<uint16_t>(finishCnt);
    if (g_lctx.fastCoreInfo_RunningTaskCnt[cid] == 0) {
        if (cid < g_lctx.blockDim) {
            tInfo.cubeIdleBitmap |= (1ULL << (cid - tInfo.cubeBitIdxBase));
            if (tInfo.unUsedAic++ == 0) {
                g_thread_has_ide_aic[ci.threadID].value = true;
            }
        } else {
            tInfo.vecIdleBitmap |= (1ULL << (cid - tInfo.vecBitIdxBase));
            if (tInfo.unUsedAiv++ == 0) {
                g_thread_has_ide_aiv[ci.threadID].value = true;
            }
        }
    }
    if (cid < g_lctx.blockDim) {
        if (tInfo.runningAic >= finishCnt) {
            tInfo.runningAic -= finishCnt;
        } else {
            mk_err("ERROR: checkComplete tInfo.runningAic < finishCnt, curTid=%d, cid=%d, tInfo.runningAic=%d, finishCnt=%d, cond=%d, ci.finishedIdx=%d\n",
                curTid, cid, tInfo.runningAic, finishCnt, cond, ci.finishedIdx);
        }
    } else {
        if (tInfo.runningAiv >= finishCnt) {
            tInfo.runningAiv -= finishCnt;
        } else {
            mk_err("ERROR: checkComplete tInfo.runningAiv < finishCnt, curTid=%d, cid=%d, tInfo.runningAiv=%d, finishCnt=%d, cond=%d, ci.finishedIdx=%d\n",
                curTid, cid, tInfo.runningAiv, finishCnt, cond, ci.finishedIdx);
        }
    }

    PROFILE_BEGIN_L(getTileTask, LOG_LEVEL_2)
    for (uint64_t i = ci.finishedIdx; i < cond; ++i) {
        size_t idx = static_cast<size_t>(i & (TASK_RING_SIZE - 1));
        const auto& task = ci.al->ring[idx];
        mk_info("checkComplete: curTid=%d cid=%d opId: %d, tileId: %d\n", curTid, cid, task.opId, task.tileId);
        if (task.opType != OP_TYPE_MIX) {
            processTaskBatch(cb, cbCtx, lastCb, ci.threadID, task);
        } else {
            uint32_t hindex = (static_cast<uint32_t>(task.opId) << OP_ID_SHIFT_BITS) + task.tileId;
            g_mix_counter[hindex]++;
            if (g_mix_counter[hindex] == 1 + g_lctx.vdc) {
                g_mix_counter[hindex] = 0;
                processTaskBatch(cb, cbCtx, lastCb, ci.threadID, task);
            }
        }
    }
    PROFILE_END_L(getTileTask, LOG_LEVEL_2, curTid)

    PROFILE_BEGIN_L(updateCheckCtx, LOG_LEVEL_2)
    tInfo.threadTileFinishCnt += finishCnt;
    ci.finishedIdx = cond;
    PROFILE_END_L(updateCheckCtx, LOG_LEVEL_2, curTid)
    return finishCnt;
#endif
}

extern "C" int lazyTileLaunch(int opCode, int tileId, int tileCnt, void* data, void *dependInfo)
{
    mk_debug("lazyTileLaunch: opCode=%d tileId=%d tileCnt=%d", opCode, tileId, tileCnt);
    const int tid = curTid;
    size_t offset = MEGA_KERNEL_TASK_SIZE * tid;
    size_t index = offset + ((g_index[tid]++) & (MEGA_KERNEL_TASK_SIZE - 1));
    g_tasks[index].opId = opCode;
    g_tasks[index].tileId = tileId;
    g_tasks[index].tileCnt = tileCnt;
    g_tasks[index].taskMode = 0;
    g_tasks[index].scoreboradPtr = nullptr;
    g_tasks[index].data = data;
    g_tasks[index].dependInfo = (struct CounterSyncInfo *)dependInfo;
    const uint32_t opType = g_lctx.opCtx[opCode].type;
    g_tasks[index].opType = static_cast<uint8_t>(opType);
    auto& lazy = g_lazyTileInfo[tid];
    if (opType == OP_TYPE_VEC) {
        lazy.indexAiv.push_back(&(g_tasks[index]));
    } else {
        lazy.indexAic.push_back(&(g_tasks[index]));
    }

    if (opType == OP_TYPE_MIX) {
        lazy.mixCnts++;
    }

    if (lazy.indexAiv.size() >= LAZY_AIV_ENQUEUE_MIN) {
        lazyTileEnque(tid, true);
    }

    size_t aicEnqueueThreshold = LAZY_AIC_ENQUEUE_MIN;
    if (opType != OP_TYPE_VEC &&
        tileCnt >= g_lctx.blockDim && g_lctx.blockDim > 0) {
        // Publish one hardware-width wave at a time.  This avoids splitting a
        // 32-tile A5 GMM into a 24-tile head and an 8-tile tail.
        aicEnqueueThreshold = std::min<size_t>(
            static_cast<size_t>(g_lctx.blockDim), LAZY_SIZE_MAX);
    }
    if (lazy.indexAic.size() >= aicEnqueueThreshold) {
        lazyTileEnque(tid, false);
    }
    return 0;
}

extern "C" int dispatchTask(int opCode, int tileId, int tileCnt, void *data, void *dependInfo)
{
    auto task = TaskEle();
    task.opId = opCode;
    task.tileId = tileId;
    task.tileCnt = tileCnt;
    task.scoreboradPtr = nullptr;
    task.data = data;
    task.dependInfo = (struct CounterSyncInfo *)dependInfo;
    auto opType = g_lctx.opCtx[opCode].type;
    task.opType = static_cast<uint8_t>(opType);

    // A full-width CUBE/MIX wave can be produced by one callback thread. Once
    // that thread has occupied all of its local AICores, publish the overflow
    // immediately so the other scheduler threads can place it on their idle
    // cores. Keep the original direct path for smaller ops: routing every
    // dispatched tile through the lazy queues adds visible scheduling latency.
    const bool olderTasksPending =
        g_taskQueueAicPending.load(std::memory_order_acquire) != 0;
    if (opType != OP_TYPE_VEC &&
        (olderTasksPending ||
         (tileCnt >= static_cast<int>(g_lctx.blockDim) &&
          g_lctx.tInfo[curTid].unUsedAic == 0))) {
        const size_t offset = MEGA_KERNEL_TASK_SIZE * curTid;
        const size_t index = offset + ((g_index[curTid]++) & (MEGA_KERNEL_TASK_SIZE - 1));
        g_tasks[index] = task;

        const uint32_t launchCnt = 1U +
            (opType == OP_TYPE_MIX ? static_cast<uint32_t>(g_lctx.vdc) : 0U);
        g_lctx.tileLaunchedCnt.fetch_add(launchCnt, std::memory_order_relaxed);
        g_taskQueueAicPending.fetch_add(1, std::memory_order_release);
        MK_ASSERT(0 == rte_ring_enqueue(g_taskQueueAic, static_cast<void*>(&g_tasks[index])));
        return 0;
    }

    if (opType == OP_TYPE_VEC) {
        g_lctx.tileLaunchedCnt.fetch_add(1, std::memory_order_relaxed);
        uint32_t cId = getCIDToLaunch(curTid, OP_TYPE_VEC);
        doLaunch(cId, task);
    } else {
        uint32_t cId = getCIDToLaunch(curTid, opType);
        g_lctx.tileLaunchedCnt.fetch_add(1, std::memory_order_relaxed);
        doLaunch(cId, task);
        if (opType == OP_TYPE_MIX) {
            const uint32_t vdc = static_cast<uint32_t>(g_lctx.vdc);
            const uint32_t vBase = static_cast<uint32_t>(g_lctx.blockDim) + cId * vdc;
            g_lctx.tileLaunchedCnt.fetch_add(vdc, std::memory_order_relaxed);
            for (uint32_t j = 0; j < vdc; ++j) {
                doLaunch(vBase + j, task);
            }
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

extern "C" int preTileLaunch(int opCode, int tileId, int tileCnt, int baseIndex, void* scoreboardPtr)
{
    auto& preload = g_preload_tileinfo[curTid];
    preload.opId = opCode;
    preload.tileId = tileId;
    preload.baseIndex = baseIndex;
    preload.tileCnt = tileCnt;
    preload.scoreboardBasePtr = scoreboardPtr;
    preload.valid = NEW_PRELOAD_INFO; // 新数据，需要下发
    return 0;
}

extern "C" int notifyPreTileRun(int cid, int opId, int tileId, int* sbp)
{
    if (unlikely(cid == -1)) {
        auto& ci = g_lctx.tInfo[curTid];
        ci.readyInfo.emplace_back(opId, tileId, sbp);
        return 0;
    }
    // auto& ci = g_lctx.coreInfo[cid];
#ifdef FAST_PATH_OPEN_CLOSE_EACH_TIME
    setReg32(cid, REG_SPR_FAST_PATH_ENABLE, REG_SPR_FAST_PATH_OPEN);
#endif
    // PROFILE_BEGIN_L(n, 0)
    // setReg(ci.globalBlockID, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG, (((uint64_t)(++ci.preLoadFlag) << PRELOAD_FLAG_SHIFT_BITS) | (ci.lastDMB)));
    auto& ci = g_lctx.coreInfo[cid];
#ifdef ENABLE_PLATFORM_A3
    setRegStnpHigh(ci, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG, ++g_lctx.preloadFlags[cid]);
#elif ENABLE_PLATFORM_A5
    setReg32(ci.globalBlockID, SOC_AIC_SC_REG_DATA_MAIN_BASE_0_REG + 4, ++g_lctx.preloadFlags[cid]);
#endif
    // PROFILE_END_L(n, 0, curTid)
#ifdef FAST_PATH_OPEN_CLOSE_EACH_TIME
    setReg32(cid, REG_SPR_FAST_PATH_ENABLE, REG_SPR_FAST_PATH_CLOSE);
#endif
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
    auto ctx = (AicCtx*)args->ctx;
    INIT_PROFILE(args->aicpuDim, (ctx->profileFlags & MEGA_PROFILE_AICPU) != 0, ctx->profileFilterLevel)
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
        }
        if (!tid) {
            // init local ctx
            mk_info("testFunc: init local ctx.");
            mk_info("kernel_launch_barrier reset with aicpuDim: %u ", args->aicpuDim);
            kernel_launch_barrier_.init(args->aicpuDim);
            g_lctx.blockDim = totalDim;
            g_lctx.cpuDim = totalThread;
            g_lctx.vdc = ctx->aivCnt / ctx->aicCnt;
            g_lctx.opCtx = ctx->opCtx;
#ifdef ENABLE_PLATFORM_A3
            g_aicRegBase = reinterpret_cast<void *>(args->regBaseAddr);
#endif
#ifdef ENABLE_PLATFORM_A5
            for (int i = 0; i< DAV_3510::MAX_CORE * 3; ++i) {
                g_regs[i] = args->regsAddr[i];
                mk_info("g_cubeRegs[%d] = %llx\n", i, g_regs[i]);
            }
#endif
            handShakeAic(ctx, totalDim, totalThread);
#if MEGAKERNEL_KO_ENABLE
            for (uint32_t i = 0; i < totalDim + totalDim * g_lctx.vdc; i++) {
                auto& ci = g_lctx.coreInfo[i];
                setReg32(ci.globalBlockID, REG_SPR_FAST_PATH_ENABLE, REG_SPR_FAST_PATH_OPEN);
            }
#endif
            g_taskQueueAic = rte_ring_create(MEGA_KERNEL_TASK_SIZE, 0, g_rings_pool[0]);
            g_taskQueueAiv = rte_ring_create(MEGA_KERNEL_TASK_SIZE, 0, g_rings_pool[1]);
            g_taskPrefetchQueueAiv = rte_ring_create(128, 0, g_rings_pool[2]);
            g_taskPrefetchQueueAic = rte_ring_create(128, 0, g_rings_pool[3]);
            g_lctx.tileLaunchedCnt = 0;
            g_lctx.tileFinishedCnt = 0;
            g_taskQueueAicPending.store(0, std::memory_order_release);

            // thread info init
            {
                uint32_t perThreadCnt = (g_lctx.blockDim + totalThread - 1) / totalThread;
                g_lctx.tInfo.resize(totalThread);
                for (uint32_t i = 0; i < totalThread; i++) {
                    auto& x = g_lctx.tInfo[i];
                    x.dispatchSignal = 0;
                    x.startBID = std::min(i * perThreadCnt, totalDim);
                    x.endBID = std::min(x.startBID + perThreadCnt, totalDim);
                    x.threadTileFinishCnt = 0;
                    x.threadTileLaunchCnt = 0;
                    x.unUsedAic = x.endBID - x.startBID;
                    x.unUsedAiv = x.unUsedAic * 2;
                    x.runningAic = 0;
                    x.runningAiv = 0;
                    x.lastAicBID = 0;
                    x.lastAivBID = 0;
                    {
                        const uint32_t cubeRange = x.endBID - x.startBID;
                        const uint32_t vecRange  = cubeRange * static_cast<uint32_t>(g_lctx.vdc);
                        x.cubeIdleBitmap = (cubeRange >= 64) ? ~0ULL : ((1ULL << cubeRange) - 1);
                        x.vecIdleBitmap  = (vecRange  >= 64) ? ~0ULL : ((1ULL << vecRange) - 1);
                        x.cubeBitIdxBase = x.startBID;
                        x.vecBitIdxBase  = g_lctx.blockDim + x.startBID * g_lctx.vdc;
                    }
                    x.readyInfo.reserve(ctx->aivCnt);
                    mk_info("thread %u startBID %u endBID %u", i, x.startBID, x.endBID);
                }
            }

            for (auto i = 0; i < g_lctx.cpuDim; ++i) {
                g_index[i] = static_cast<size_t>(MEGA_KERNEL_TASK_SIZE * i);
                g_preload_tileinfo[i].valid = OLD_PRELOAD_INFO;
            }

            g_lazyTileInfo.resize(g_lctx.cpuDim);
            for (auto i = 0; i < g_lctx.cpuDim; ++i) {
                g_lazyTileInfo[i].indexAiv.reserve(LAZY_SIZE_MAX);
                g_lazyTileInfo[i].indexAic.reserve(LAZY_SIZE_MAX);
                g_lazyTileInfo[i].mixCnts = 0;
                g_thread_has_ide_aic[i].value = true;
                g_thread_has_ide_aiv[i].value = true;
            }
        }
    }
    if (!tid) {
        // Each MIX op owns one 256-byte counter slot. Reset only slots used by
        // this graph instead of writing the fixed 2 MiB backing array.
        constexpr uint32_t mixSlotSize = 1U << OP_ID_SHIFT_BITS;
        constexpr uint32_t maxMixOps = MIX_COUNTER_SIZE / mixSlotSize;
        const uint32_t opCount = std::min(static_cast<uint32_t>(ctx->opLen), maxMixOps);
        for (uint32_t opId = 0; opId < opCount; ++opId) {
            if (ctx->opCtx[opId].type == OP_TYPE_MIX) {
                memset_s(g_mix_counter + opId * mixSlotSize, mixSlotSize, 0, mixSlotSize);
            }
        }
    }
    pthread_barrier_wait(&g_barrier);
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
            mk_debug("testFunc: first cb returned %d, tileLaunchedCnt=%ld lazyAic=%zu lazyAiv=%zu",
                     cbRet, g_lctx.tileLaunchedCnt.load(),
                     g_lazyTileInfo[tid].indexAic.size(), g_lazyTileInfo[tid].indexAiv.size());
            lazyTileEnque(tid, true);
            lazyTileEnque(tid, false);
            mk_debug("testFunc: after lazyTileEnque, tileLaunchedCnt=%ld", g_lctx.tileLaunchedCnt.load());
        } else if (flags == MEGA_KERNEL_LONG_RUN_MODE) {
            // start a thread for long running mode
            std::call_once(aicpu_agent_flag, start_afd_service, cb, args, TILE_OP_TASK, 0, 1);
        }
    }

    pthread_barrier_wait(&g_barrier);
    PROFILE_END_L(firstCB, LOG_LEVEL_1, curTid)

    PROFILE_BEGIN_L(work, LOG_LEVEL_1)
    int cidTmp = -1;
    int vidTmp = -1;
    uint32_t available = 0;
    uint64_t finishCnt;

    // A scheduler thread executes this function once per forward. Keep the
    // vector capacity across invocations to avoid allocator traffic on the
    // callback hot path.
    static thread_local std::tuple<int, int, std::vector<int>> lastCb;

    for (; (ci.threadTileFinishCnt != ci.threadTileLaunchCnt) || (checkFinish() == false);) {
        PROFILE_BEGIN_L(checkComplete, LOG_LEVEL_2)
        finishCnt = 0;
        // 关键优化: runningAic/runningAiv 是本线程所有核上正在运行的任务数。
        // doLaunch 同时 ++runningTaskCnt 与 ++runningAic/Aiv; checkComplete 同时 --runningTaskCnt 与
        // -=finish。因此 runningAic+runningAiv==0 ⟺ 本线程所有核 runningTaskCnt==0 ⟺ checkComplete 对
        // 所有核都走 runningTaskCnt==0 早退路径返回 0。此时跳过整个 (endBID-startBID)*(1+vdc) 次轮询，
        // finishCnt 必为 0，直接进入 dispatch/launch 阶段。空闲迭代由此省掉全部核心轮询的 cache miss。
        if (ci.runningAic | ci.runningAiv) {
            std::get<2>(lastCb).clear();
            std::get<0>(lastCb) = -10086;  // 为什么是-10086，防止被cb识别为opcode -1
            for (uint32_t bid = ci.startBID; bid < ci.endBID; ++bid) {
                finishCnt += checkComplete(static_cast<int>(bid), cb, cbData, lastCb);
                const uint32_t vecBase = totalDim + bid * vdc;
                for (uint32_t sbid = 0; sbid < vdc; ++sbid) {
                    finishCnt += checkComplete(static_cast<int>(vecBase + sbid), cb, cbData, lastCb);
                }
            }
            if (finishCnt > 0) {
                PROFILE_BEGIN_L(processTaskBatchCB, LOG_LEVEL_2)
                cb(cbData, std::get<0>(lastCb), std::get<2>(lastCb), std::get<1>(lastCb), curTid,
                    static_cast<int>(totalThread));
                PROFILE_END_L(processTaskBatchCB, LOG_LEVEL_2, curTid)
                lazyTileEnque(tid, true);
                lazyTileEnque(tid, false);
                g_lctx.tileFinishedCnt.fetch_add(finishCnt, std::memory_order_release);
            }
        }
        handleDispatchedTasks(cb);
#if PRETILE_ENABLE
        PROFILE_BEGIN_L(readyQue, LOG_LEVEL_2)
        for (size_t i = 0; i < ci.readyInfo.size();) {
            auto &info = ci.readyInfo[i];
            if (*(info.scoreboardPtr) != -1) {
                notifyPreTileRun(*(info.scoreboardPtr), info.opId,  info.tileId, info.scoreboardPtr);
                std::swap(info, ci.readyInfo.back());
                ci.readyInfo.pop_back();
            } else {
                ++i;
            }
        }
        PROFILE_END_L(readyQue, LOG_LEVEL_2, curTid)
#endif
        auto hasIdeAic = [&] {
            for (uint32_t i = 0; i < totalThread; ++i) {
                if (g_thread_has_ide_aic[i].value) {
                    return true;
                }
            }
            return false;
        };
        auto hasIdeAiv = [&] {
            for (uint32_t i = 0; i < totalThread; ++i) {
                if (g_thread_has_ide_aiv[i].value) {
                    return true;
                }
            }
            return false;
        };

        PROFILE_END_L(checkComplete, LOG_LEVEL_2, curTid)
        PROFILE_BEGIN_L(doLaunch, LOG_LEVEL_2)
        bool hasNormTask = false;
        TaskEle* ele[DEQUEUE_MAX] = {nullptr};
        if ((ci.startBID < ci.endBID) && (ci.unUsedAic != 0 || (!hasIdeAic() && ci.runningAic <= aicThresh))) {
            // PROFILE_BEGIN_L(dequeueRte, LOG_LEVEL_0)
            uint32_t dequeueRet = rte_ring_dequeue_burst_elem(g_taskQueueAic, (void**)(&ele[0]), sizeof(TaskEle*),
                std::max(1U, std::min(DEQUEUE_MAX, ci.unUsedAic)), &available);
            // PROFILE_END_L(dequeueRte, LOG_LEVEL_0, curTid)
            if (dequeueRet > 0) {
                for (uint32_t j = 0; j < dequeueRet; j++) {
                    if (likely(ele[j]->taskMode != MEGA_KERNEL_TASK_MODE)) {
                        PROFILE_BEGIN_L(computeCID, LOG_LEVEL_2)
                        uint32_t currId = getCIDToLaunch(tid, ele[j]->opType);
                        PROFILE_END_L(computeCID, LOG_LEVEL_2, curTid)

                        PROFILE_BEGIN_L(enqueueAIC, LOG_LEVEL_2)
                        MK_ASSERT(0 == doLaunch(currId, *ele[j]));

                        if (ele[j]->opType == OP_TYPE_MIX) {
                            const uint32_t vecBase = totalDim + currId * vdc;
                            for (uint32_t i = 0; i < vdc; ++i) {
                                MK_ASSERT(0 == doLaunch(vecBase + i, *ele[j]));
                            }
                        }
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
                            e.dependInfo = ele[j]->dependInfo;
                            doLaunch(bid, e);
                            if (ele[j]->opType == OP_TYPE_MIX) {
                                const uint32_t vecBase = totalDim + bid * vdc;
                                for (uint32_t i = 0; i < vdc; ++i) {
                                    doLaunch(vecBase + i, e);
                                }
                            }
                        }
                    }
                }
                // Keep dequeued tasks pending until every task in this burst
                // has been issued, so a callback cannot launch newer work in
                // the small window between dequeue and doLaunch.
                g_taskQueueAicPending.fetch_sub(dequeueRet, std::memory_order_acq_rel);
                PROFILE_END_L(doLaunch, LOG_LEVEL_2, curTid)
                hasNormTask = true;
            }
        }
        if ((ci.startBID < ci.endBID) && (ci.unUsedAiv != 0 || (!hasIdeAiv() && ci.runningAiv <= aivThresh))) {
            // PROFILE_BEGIN_L(dequeueRte, LOG_LEVEL_0)
            uint32_t dequeueRet = rte_ring_dequeue_burst_elem(g_taskQueueAiv, (void**)(&ele[0]), sizeof(TaskEle*),
                std::max(1U, std::min(DEQUEUE_MAX, ci.unUsedAiv)), &available);
            // PROFILE_END_L(dequeueRte, LOG_LEVEL_0, curTid)
            if (dequeueRet > 0) {
                for (uint32_t j = 0; j < dequeueRet; j++) {
                    if (likely(ele[j]->taskMode != MEGA_KERNEL_TASK_MODE)) {
                        PROFILE_BEGIN_L(computeCID, LOG_LEVEL_2)
                        auto& opCtx = ctx->opCtx[ele[j]->opId];
                        uint32_t currId = getCIDToLaunch(tid, opCtx.type);
                        PROFILE_END_L(computeCID, LOG_LEVEL_2, curTid)

                        PROFILE_BEGIN_L(enqueueAIC, LOG_LEVEL_2)
                        MK_ASSERT(0 == doLaunch(currId, *ele[j]));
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
                            e.dependInfo = ele[j]->dependInfo;
                            doLaunch(bid, e);
                            if (ele[j]->opType == OP_TYPE_MIX) {
                                const uint32_t vecBase = totalDim + bid * vdc;
                                for (uint32_t i = 0; i < vdc; ++i) {
                                    doLaunch(vecBase + i, e);
                                }
                            }
                        }
                    }
                }
                PROFILE_END_L(doLaunch, LOG_LEVEL_2, curTid)
                hasNormTask = true;
            }
        }
        // 不能获取正常任务，且存在空闲aiv，进行预取操作
        if (!hasNormTask && ci.unUsedAiv != 0) {
            uint32_t dequeueRet = rte_ring_dequeue_burst_elem(
                g_taskPrefetchQueueAiv, (void**)(&ele[0]), sizeof(TaskEle *),
                std::max(1U, std::min(DEQUEUE_MAX, ci.unUsedAiv)), &available);
            // PROFILE_END_L(dequeueRte, LOG_LEVEL_0, curTid)
            if (dequeueRet > 0) {
                for (uint32_t j = 0; j < dequeueRet; j++) {
                    if (likely(ele[j]->taskMode != MEGA_KERNEL_TASK_MODE)) {
                        PROFILE_BEGIN_L(computeCID, LOG_LEVEL_2)
                        auto& opCtx = ctx->opCtx[ele[j]->opId];
                        uint32_t currId = getCIDToLaunch(tid, opCtx.type);
                        *static_cast<int*>(ele[j]->scoreboradPtr) = static_cast<int>(currId);
                        uint64_t cl = ALIGN_DOWN(reinterpret_cast<uint64_t>(ele[j]->scoreboradPtr), 64);
                        asm volatile("dc civac, %[ptr]" : : [ptr] "r"(cl) : "memory");
                        PROFILE_END_L(computeCID, LOG_LEVEL_2, curTid)

                        PROFILE_BEGIN_L(enqueueAIV, LOG_LEVEL_2)
                        // mk_debug("prelaunch op %d tile %d sbptr %p", ele[j]->opId, ele[j]->tileId, ele[j]->scoreboradPtr)
                        MK_ASSERT(0 == doLaunch(currId, *ele[j]));
                        PROFILE_END_L(enqueueAIV, LOG_LEVEL_2, curTid)
                    }
                }
                PROFILE_END_L(doLaunch, LOG_LEVEL_2, curTid)
            }
        }
        // 预调度保持开启，但只有更早的普通 AIC 任务全部完成下发后才可取
        // 预调度队列，避免下游算子抢占上游 wave 尚未覆盖的空闲核。
        if (!hasNormTask && ci.unUsedAic != 0 &&
            g_taskQueueAicPending.load(std::memory_order_acquire) == 0) {
            uint32_t dequeueRet = rte_ring_dequeue_burst_elem(g_taskPrefetchQueueAic, (void**)(&ele[0]),
                sizeof(TaskEle *), std::max(1U, std::min(DEQUEUE_MAX, ci.unUsedAic)), &available);
            if (dequeueRet > 0) {
                for (uint32_t j = 0; j < dequeueRet; j++) {
                    if (likely(ele[j]->taskMode != MEGA_KERNEL_TASK_MODE)) {
                        PROFILE_BEGIN_L(computeCID, LOG_LEVEL_2)
                        auto& opCtx = ctx->opCtx[ele[j]->opId];
                        uint32_t currId = getCIDToLaunch(tid, opCtx.type);
                        *static_cast<int*>(ele[j]->scoreboradPtr) = static_cast<int>(currId);
                        uint64_t cl = ALIGN_DOWN(reinterpret_cast<uint64_t>(ele[j]->scoreboradPtr), 64);
                        asm volatile("dc civac, %[ptr]" : : [ptr] "r"(cl) : "memory");
                        PROFILE_END_L(computeCID, LOG_LEVEL_2, curTid)

                        PROFILE_BEGIN_L(enqueueAIC, LOG_LEVEL_2)
                        // mk_debug("prelaunch op %d tile %d sbptr %p dequeueRet %d", ele[j]->opId, ele[j]->tileId, ele[j]->scoreboradPtr, dequeueRet)
                        MK_ASSERT(0 == doLaunch(currId, *ele[j]));
                        PROFILE_END_L(enqueueAIC, LOG_LEVEL_2, curTid)
                        if (unlikely(opCtx.type == OP_TYPE_MIX)) {
                            const uint32_t vecBase = totalDim + currId * vdc;
                            for (uint32_t i = 0; i < vdc; ++i) {
                                MK_ASSERT(0 == doLaunch(vecBase + i, *ele[j]));
                            }
                        }
                    }
                }
                PROFILE_END_L(doLaunch, LOG_LEVEL_2, curTid)
            }
        }
    }
    PROFILE_END_L(work, LOG_LEVEL_1, curTid);
    PROFILE_BEGIN_L(quitLoop, LOG_LEVEL_1)
    TaskEle quitEle;
    quitEle.opId = QUIT_OPCODE;
    for (uint32_t bid = ci.startBID; bid < ci.endBID; ++bid) {
        doLaunch(bid, quitEle);
        const uint32_t vecBase = totalDim + bid * vdc;
        for (uint32_t sbid = 0; sbid < vdc; ++sbid) {
            doLaunch(vecBase + sbid, quitEle);
        }
    }
    const uint32_t totalHSCnt = totalDim + totalDim * vdc;
    //const int totalCnt = ctx->aivCnt + ctx->aicCnt;
    auto al = ctx->local;
    // 每个线程只等待自己刚下发 QUIT 的核（[startBID,endBID) 的 AIC 及对应 AIV）。
    // 原实现中所有线程都串行逐核轮询全部 totalHSCnt 个核，且每核等待循环内带
    // nanosleep(1us)：实际睡眠受内核定时器粒度影响通常 ~55us+，任一核首次轮询未
    // 就绪即付出一个睡眠量子的检测延迟，串行结构使其随核数累积，是 quitLoop 偏慢
    // 的主因。改为单趟轮询本线程全部核 + 纯自旋 + 全局 100ms 截止：总等待 = 最慢核
    // 的退出时间，与核数无关。随后的 pthread_barrier_wait 保证所有线程的核都退出后
    // tid0 才写 STAGE_QUIT_ACK，语义不变。
    uint32_t quitCnt = 0;
    const uint32_t myCnt = (ci.endBID - ci.startBID) * (1 + vdc);
    const auto quitDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    while (quitCnt < myCnt) {
        quitCnt = 0;
        for (uint32_t bid = ci.startBID; bid < ci.endBID; ++bid) {
            const auto& x = *g_lctx.coreInfo[bid].al;
            if ((__atomic_load_n(&x.dfxSts, __ATOMIC_ACQUIRE) & DFX_STS_MASK) == STAGE_QUIT) {
                quitCnt++;
            }
            const uint32_t vecBase = totalDim + bid * vdc;
            for (uint32_t sbid = 0; sbid < vdc; ++sbid) {
                const auto& v = *g_lctx.coreInfo[vecBase + sbid].al;
                if ((__atomic_load_n(&v.dfxSts, __ATOMIC_ACQUIRE) & DFX_STS_MASK) == STAGE_QUIT) {
                    quitCnt++;
                }
            }
        }
        if (quitCnt < myCnt) {
            cpu_relax();
            if (std::chrono::steady_clock::now() > quitDeadline) { // wait 100ms max
                mk_debug("STAGE_QUIT wait timeout (%u of %u ok)\n", quitCnt, myCnt);
                return false;
            }
        }
    }
    mk_debug("STAGE_QUIT status check ok (%u cores)\n", quitCnt);
    mb();
    PROFILE_END_L(quitLoop, LOG_LEVEL_1, curTid)
    pthread_barrier_wait(&g_barrier);
    //quit all aicore
    uninitialed();
    //mk_debug("uninitialed tid %d, ci.startBID %d, ci.endBID %d", tid,  ci.startBID, ci.endBID);
#ifdef ENABLE_PLATFORM_A3
    // todo A3 PROFILING BUG
    if (g_devId % 2 == 0) {
#endif
        PROFILE_DUMP(curTid)
#ifdef ENABLE_PLATFORM_A3
    }
#endif
    if (ctx->profileFlags & MEGA_PROFILE_AICORE) {
#ifdef ENABLE_PLATFORM_A3
    if (g_devId % 2 == 0) {
#endif
        DumpAicoreProf(ctx, curTid);
#ifdef ENABLE_PLATFORM_A3
    }
#endif
    //mk_debug("DumpAicoreProf tid %d, ci.startBID %d, ci.endBID %d", tid,  ci.startBID, ci.endBID);
    }
    if (!tid) {
        for (uint32_t i = 0; i < totalHSCnt; i++) {
            auto& ci = g_lctx.coreInfo[i];
            setReg32(ci.globalBlockID, REG_SPR_FAST_PATH_ENABLE, REG_SPR_FAST_PATH_CLOSE);
        }
        mb();
        for (uint32_t i = 0; i < totalHSCnt; i++) {
            auto& x = al[i];
            __atomic_store_n(&x.dfxSts, STAGE_QUIT_ACK, __ATOMIC_RELEASE);
        }

#if MEGAKERNEL_KO_ENABLE
        // 正常退出关闭REG_SPR_FAST_PATH_ENABLE寄存器
        if (g_ko_fd >= 0) {
            close(g_ko_fd);
            g_ko_fd = -1;
        }
#endif
        pthread_barrier_destroy(&g_barrier);
    }
    return 0;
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
            size_t offset = MEGA_KERNEL_TASK_SIZE * cpuId;
            size_t index = offset + ((g_index[cpuId]++) & (MEGA_KERNEL_TASK_SIZE - 1));
            g_tasks[index].opId = opCode;
            g_tasks[index].tileId = 0;
            g_tasks[index].tileCnt = tileCnt;
            g_tasks[index].data = data;
            g_tasks[index].taskMode = MEGA_KERNEL_TASK_MODE;
            g_tasks[index].scoreboradPtr = nullptr;
            g_tasks[index].dependInfo = nullptr;
            MK_ASSERT(0 == rte_ring_enqueue(g_taskQueue, (void*)index));
            ++g_lctx.tileLaunchedCnt;
        }
    }
    return 0;
}

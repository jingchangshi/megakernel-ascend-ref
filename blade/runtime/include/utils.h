#pragma once

#include <string>
#include <ostream>
#include <cstdint>
//#include "aicpu_prof.h"

#if !defined(__CCE_AICORE__) && !defined(__gm__)
#define __gm__
#endif

#define MEGA_MAX_AIC_CTX_SIZE (2UL<<20)
// BS=1场景大小作为默认值，后续超出会重新分配
#define MEGA_DEFAULT_CB_CTX_SIZE (4UL<<20)
#define MEGA_COND_REGION_SIZE 16384
#define DFX_AIV_FLAG (1<<16)
#define DFX_AIC_FLAG (2<<16)
#define DFX_STS_MASK 0xffff
#define AICPU_LOG_MAX_SIZE (2UL<<20)

enum AicDfxSts{
    STAGE_INIT = 0,
    STAGE_START, //1
    STAGE_AICPU_HS, //2
    STAGE_READY, //3
    STAGE_START_LOOP,
    STAGE_QUIT,
    STAGE_QUIT_ACK
};

#define QUIT_OPCODE ((uint16_t)(-1))
#define TASK_RING_SIZE 16
static_assert((TASK_RING_SIZE & (TASK_RING_SIZE - 1)) == 0,
              "TASK_RING_SIZE must be a power of two");
static_assert(TASK_RING_SIZE * 2 < 256,
              "uint8 cond counter must exceed all in-flight notifications");
#define MAX_BYTE_SIZE (67584)  // 每个ringbuffer最大空间占用
#define NUM_RINGS 5      // 最多申请多少个ringbuffer

#define AICORE_MAX_EVENT_NUMS 10000         // 每核最多纪录10000个profile数据
#define PROF_DUMP_TIMEOUT_CYCLES (10 * 50 * 1000 * 1000)

struct TaskStat {
    int16_t opId;
    int16_t tileId;
    int32_t reserved;
    int64_t execStart;
    int64_t execEnd;
    int64_t align[5]; // Cacheline 对齐
};

struct Metrics {
  int64_t taskCount;
  int64_t isMetricStop;
  int64_t align[6];  // Cacheline 对齐
  TaskStat tasks[AICORE_MAX_EVENT_NUMS];
};

// One writer per fixed queue entry. Padding prevents cross-core cacheline
// writeback from overwriting a neighboring sample; no sampling atomics needed.
struct __attribute__((aligned(64))) StaticTileCost {
    uint64_t ticks;
    uint64_t padding[7];
};

#define COUNTER_DEP_MAX_NUM 768
#define MY_COUNTER_MAX_NUM 8

// TaskEle::launchMeta high 32 bits. Keep the pre-dispatch hot fields in the
// task ring cacheline so AICore does not have to fetch the CounterSyncInfo
// header before deciding whether to wait/notify.
constexpr uint32_t TASK_SYNC_MY_COUNT_MASK = 0xFU;
constexpr uint32_t TASK_SYNC_DEP_COUNT_SHIFT = 4U;
constexpr uint32_t TASK_SYNC_DEP_COUNT_MASK = 0x3FFU;
constexpr uint32_t TASK_SYNC_SKIP_SHIFT = 14U;
constexpr uint32_t TASK_SYNC_NEXT_SKIP_SHIFT = 15U;
static_assert(COUNTER_DEP_MAX_NUM <= TASK_SYNC_DEP_COUNT_MASK,
              "depCount does not fit in TaskEle::launchMeta");
static_assert(MY_COUNTER_MAX_NUM <= TASK_SYNC_MY_COUNT_MASK,
              "myCount does not fit in TaskEle::launchMeta");

constexpr uint32_t TASK_SYNC_INLINE_SYNC_SHIFT = 16U;

// Sentinel stored in OpCtx.syncMeta when an op's tiles do NOT share a single
// unified syncMeta (myCount/depCount/skipPreDispatch/nextTileSkipPreDispatch
// differ across tiles). Then host falls back to reading dependInfo's four
// fields per tile; AICore itself only ever reads syncMeta from launchMeta high
// 32 bits. uint32_t -1 == 0xFFFFFFFF.
constexpr uint32_t SYNC_META_SENTINEL = 0xFFFFFFFFu;

// 同步信息: 每个 tile 一个 CounterSyncInfo
// 同步: AI Core 自旋等待 *myCounter == 0
// 通知: AI Core 对出边计数器 atomic_sub(depList[i], 1)
// myCounter/depList 存的是相对 counters 首地址的"字节偏移"(uint32), 不再存绝对指针;
// AI Core 通过 AicCtx.countersBase + offset 重建计数器绝对地址, 以压缩本结构体体积.
struct __attribute__((aligned(64))) CounterSyncInfo {
    uint16_t myCount;
    uint32_t myCounter[MY_COUNTER_MAX_NUM];      // 相对 countersBase 的字节偏移, 自身节点+虚拟节点
    uint16_t depCount;                           // 出边数
    uint16_t skipPreDispatch;
    uint16_t inlineSync;  // Must match builder HostCounterSyncInfo.
    uint16_t nextTileSkipPreDispatch;
    uint32_t depListOffset;
};

// Pack opId/tileId/tileCnt into the single dispatchHeader word that AICore reads
// from the task ring (aicore_task.h ExecuteTile). Every TaskEle that reaches doLaunch
// (and is copied into the ring via `*tgt = ele`) MUST carry a dispatchHeader built
// by this helper; AICore no longer reads the individual opId/tileId/tileCnt fields.
static inline uint64_t packDispatchHeader(uint16_t opId, uint16_t tileId, uint16_t tileCnt, uint8_t opType)
{
    return ((uint64_t)opId << 48) |
           ((uint64_t)tileId << 32) |
           ((uint64_t)tileCnt << 16) |
           ((uint64_t)opType);
}

struct TaskEleSlot {
    uint8_t opType; // aic/aiv/mix
    uint8_t reverse[1]; // 占位
    uint16_t tileCnt;
    uint16_t tileId;
    uint16_t opId;
};

union TaskUnionSlot  {
    uint64_t dispatchHeader;
    struct TaskEleSlot eleSlot;
};


struct __attribute__((aligned(64))) TaskEle {
    uint16_t opId;
    uint16_t tileId;
    uint16_t tileCnt;
    uint8_t taskMode = 0; // default mode
    uint8_t opType = 0; // aic/aiv/mix
    uint64_t dispatchHeader; // packed opId/tileId/tileCnt in an AICore ring slot
    uint64_t launchMeta = 0; // low 32 bits: MK_KernelType; high 32 bits: packed pre-dispatch metadata.
    __gm__ void *data = nullptr; // args ptr
    __gm__ struct CounterSyncInfo *dependInfo = nullptr;
    // OpCtx hot fields inlined into the ring cacheline so AICore never fetches
    // OpCtx. Filled by host (aicpu_manager) from g_lctx.opCtx[opCode] when the
    // TaskEle is constructed; AICore reads them from ringEle directly. These 24B
    // exactly fill the 64B cacheline (40B used above + 24B here).
    void *addr = nullptr;                // device kernel func addr (OpCtx.addr, default AS — gets uintptr_t-cast & called, must match OpCtx.addr's non-__gm__ void*)
    int64_t mix_aiv_offset = 0;           // AIV func offset (OpCtx.mix_aiv_offset)
    uint32_t args_offset = 0;             // ios region offset (OpCtx.args_offset)
    uint32_t tiling_offset = 0;           // args region offset (OpCtx.tiling_offset)
    TaskEle() = default;
    TaskEle(uint16_t opIdIN, uint16_t tileIdIn, uint16_t tileCntIn)
        : opId(opIdIN), tileId(tileIdIn), tileCnt(tileCntIn),
          dispatchHeader(packDispatchHeader(opIdIN, tileIdIn, tileCntIn, 0)){};

};

enum {
  OLD_PRELOAD_INFO = 0,
  NEW_PRELOAD_INFO
};

struct __attribute__((aligned(64))) PreloadTaskInfo {
    uint16_t opId;
    int16_t tileId; // -1代表下发所有tile
    uint32_t baseIndex; // 算子tile0对应的全局index
    uint16_t tileCnt;
    uint64_t valid = OLD_PRELOAD_INFO;
    __gm__ void* scoreboardBasePtr = nullptr; // 存储下发核的cid
};

struct __attribute__((aligned(64))) AicLocal{
    volatile uint64_t _lastInfo; // for debug
    uint16_t blockID;
    uint16_t coreID;
    uint16_t subBlockID;
    uint16_t globalBlockID;
    volatile uint32_t dfxSts; //for dfx and handshake
    // 该核在 cond region 中的 int32 设备地址(按 AICPU 线程分段布局, handShakeAic 时由 AICPU 写入)。
    // A5: 每核独占 4 字节 int32 槽, atomicAdd 直接加不污染邻居; A3 使用 COND 寄存器通知。
    // 布局: 段内每核占 4 字节, segSize 按 4B*segCidCnt 向 64 对齐。
    __gm__ int32_t* condAddr = nullptr;
    TaskEle ring[TASK_RING_SIZE]__attribute__((aligned(64))); //aicore read-only, or will have data inconsistency
};


constexpr uint32_t TRITON_FLAG = 0x0100;
constexpr uint32_t OP_TYPE_MASK = 0x00FF;

enum class MK_KernelType: uint32_t {
    // Base types (in lower bits)
    CUBE = 0,
    VEC  = 1,
    MIX  = 2,

    // AscendC variants (no extra flag)
    AscendC_CUBE = CUBE,
    AscendC_VEC  = VEC,
    AscendC_MIX  = MIX,

    // Triton variants (with TRITON_FLAG set)
    TRITON_CUBE = TRITON_FLAG | CUBE,
    TRITON_VEC  = TRITON_FLAG | VEC,
    TRITON_MIX  = TRITON_FLAG | MIX
};

inline std::string to_string(MK_KernelType type)
{
    auto opType = static_cast<uint32_t>(type);
    if (opType & TRITON_FLAG) {
        switch (opType & OP_TYPE_MASK) {
            case static_cast<uint32_t>(MK_KernelType::CUBE):
                return "TRITON_CUBE";
            case static_cast<uint32_t>(MK_KernelType::VEC):
                return "TRITON_VEC";
            case static_cast<uint32_t>(MK_KernelType::MIX):
                return "TRITON_MIX";
        }
    }
    switch (opType & OP_TYPE_MASK) {
        case static_cast<uint32_t>(MK_KernelType::CUBE):
            return "AscendC_CUBE";
        case static_cast<uint32_t>(MK_KernelType::VEC):
            return "AscendC_VEC";
        case static_cast<uint32_t>(MK_KernelType::MIX):
            return "AscendC_MIX";
    }
    return "UNKNOWN";
}

inline std::ostream& operator<<(std::ostream& os, MK_KernelType type)
{
    os << to_string(type);
    return os;
}

// Pure-scalar pack of the pre-dispatch sync metadata (launchMeta high 32 bits).
// Shared by runtime (packLaunchMeta) and builder (launch_planner per-op
// aggregation) so both sides agree on the exact bit layout. Host-safe: no
// __gm__/CCE dependency, usable from builder code.
// inlineSync 默认 0: 仅试点已迁移算子 (builder 白名单) 传 1, 见 TASK_SYNC_INLINE_SYNC_SHIFT.
static constexpr uint32_t packSyncMeta(uint32_t myCount, uint32_t depCount,
                                       uint32_t skipPreDispatch, uint32_t nextTileSkipPreDispatch,
                                       uint32_t inlineSync = 0)
{
    return myCount
         | (depCount << TASK_SYNC_DEP_COUNT_SHIFT)
         | (skipPreDispatch << TASK_SYNC_SKIP_SHIFT)
         | ((nextTileSkipPreDispatch != 0) << TASK_SYNC_NEXT_SKIP_SHIFT)
         | ((inlineSync != 0) << TASK_SYNC_INLINE_SYNC_SHIFT);
}

static_assert(((packSyncMeta(MY_COUNTER_MAX_NUM, COUNTER_DEP_MAX_NUM, 1, 1)
                >> TASK_SYNC_DEP_COUNT_SHIFT) & TASK_SYNC_DEP_COUNT_MASK)
              == COUNTER_DEP_MAX_NUM,
              "maximum depCount must round-trip through syncMeta");
static_assert(((TASK_SYNC_DEP_COUNT_MASK << TASK_SYNC_DEP_COUNT_SHIFT) &
              ((1U << TASK_SYNC_SKIP_SHIFT) | (1U << TASK_SYNC_NEXT_SKIP_SHIFT))) == 0,
              "depCount and skip flags overlap in syncMeta");

// Pack the per-launch metadata AICore reads from the task ring cacheline so it
// can decide wait/notify without first fetching the CounterSyncInfo header.
//   low  32 bits : MK_KernelType (full kernel_type, incl. TRITON_FLAG)
//   high 32 bits : syncMeta AICore reads from here (it does NOT fetch OpCtx;
//                  addr/args_offset/tiling_offset/mix_aiv_offset ride in TaskEle).
// opSyncMeta is OpCtx.syncMeta for this op:
//   != SYNC_META_SENTINEL : all tiles share one syncMeta; use it directly and
//                           SKIP the dependInfo four-field read (host hot-path
//                           saving). Built by builder's per-op aggregation.
//   == SYNC_META_SENTINEL : tiles differ; fall back to reading dependInfo's four
//                           fields per tile and packing them via packSyncMeta.
// Every TaskEle that reaches doLaunch MUST carry a launchMeta built by this helper.
static inline uint64_t packLaunchMeta(MK_KernelType kernelType,
                                      __gm__ const CounterSyncInfo *dependInfo,
                                      uint32_t opSyncMeta, int curTid)
{
    uint32_t syncMeta = 0;
    if (opSyncMeta != SYNC_META_SENTINEL) {
        // Unified: builder pre-aggregated, reuse directly.
        syncMeta = opSyncMeta;
    } else if (dependInfo != nullptr) {
	uint32_t myCount = static_cast<uint32_t>(dependInfo->myCount);
	uint32_t depCount = static_cast<uint32_t>(dependInfo->depCount);
	uint32_t skipPreDispatch = static_cast<uint32_t>(dependInfo->skipPreDispatch);
	uint32_t nextTileSkipPreDispatch = static_cast<uint32_t>(dependInfo->nextTileSkipPreDispatch);

        syncMeta = packSyncMeta(myCount, depCount, skipPreDispatch, nextTileSkipPreDispatch,
                                static_cast<uint32_t>(dependInfo->inlineSync));
    }
#if !defined(ENABLE_PRE_DISPATCH)
    // Kernel ABI is independent of dependency pre-dispatch. Keep only its bit.
    syncMeta &= (1U << TASK_SYNC_INLINE_SYNC_SHIFT);
#endif
    return static_cast<uint64_t>(static_cast<uint32_t>(kernelType))
         | (static_cast<uint64_t>(syncMeta) << 32U);
}

inline bool is_triton_op_type(MK_KernelType type)
{
    return (static_cast<uint32_t>(type) & TRITON_FLAG) != 0;
}

inline bool is_mix_op_type(MK_KernelType type)
{
    return (static_cast<uint32_t>(type) & OP_TYPE_MASK) == static_cast<uint32_t>(MK_KernelType::MIX);
}

inline bool is_aic_op_type(MK_KernelType type)
{
    return (static_cast<uint32_t>(type) & OP_TYPE_MASK) == static_cast<uint32_t>(MK_KernelType::CUBE);
}

inline bool is_aiv_op_type(MK_KernelType type)
{
    return (static_cast<uint32_t>(type) & OP_TYPE_MASK) == static_cast<uint32_t>(MK_KernelType::VEC);
}

enum{
    OP_TYPE_CUBE = 101,
    OP_TYPE_VEC,
    OP_TYPE_MIX,
};

struct __attribute__((aligned(64))) OpCtx{
    void *addr;
    // In mix ops, addr stands for the addr of mix_aic, and addr + mix_aiv_offset stands for mix_aiv
    int64_t mix_aiv_offset;
    uint32_t args_offset;
    uint32_t tiling_offset;
    uint32_t type;
    MK_KernelType kernel_type;
    // Per-op unified pre-dispatch syncMeta (packed myCount/depCount/skip/nextSkip),
    // valid for all tiles of this op when != SYNC_META_SENTINEL. Host (aicpu
    // packLaunchMeta) then uses it directly as launchMeta high 32 bits, skipping
    // the per-tile dependInfo four-field read. == SYNC_META_SENTINEL means tiles
    // differ; host falls back to reading dependInfo per tile. AICore does NOT read
    // this field — it reads syncMeta only from launchMeta high 32 bits.
    uint32_t syncMeta;
    char _end_pos[0];
};

struct AicCtx{
    __gm__ struct AicLocal* local = nullptr;
    __gm__ struct Metrics* profSts = nullptr;
    uint32_t profileFlags = 0;
    int32_t profileFilterLevel = 0;
    size_t cbHash;
    uint16_t opLen;
    uint16_t blockDim;
    uint16_t aicCnt, aivCnt;
    uint16_t devId;
    uint64_t fftsAddr;
    uint16_t ioCapacity;
    uintptr_t workspace;
    // counters 数组在 GM 中的首地址(device addr). CounterSyncInfo.myCounter/depList 存的
    // 是相对此地址的字节偏移, AI Core 用 countersBase + offset 重建计数器绝对地址.
    __gm__ uint8_t *countersBase = nullptr;
    struct OpCtx opCtx[0];
};

// Separate wrapper keeps the dynamic AicCtx/ring ABI unchanged.
struct StaticAicCtx {
    // Descriptors are materialized in lane-queue order. CSR offsets index
    // this array directly, including one copy per participant for MIX.
    __gm__ TaskEle *tasks;
    __gm__ uint32_t *offsets;
};

enum MegaProfileFlags : uint32_t {
    MEGA_PROFILE_AICPU = 1U << 0,
    MEGA_PROFILE_AICORE = 1U << 1,
    MEGA_PROFILE_HOST_EXPORT = 1U << 2, // Host owns collection and file IO.
    MEGA_SAMPLE_TILE_COSTS = 1U << 3, // Compact HBM samples, no event trace.
};

#ifndef __CCE_AICORE__
#include <vector>
#include <stdint.h>
#include <execinfo.h>
#include <stddef.h>

#define BUILD_BUG_ON(condition) ((void)sizeof(char[1 - 2 * !!(condition)]))
#ifndef likely
#define likely(x) __builtin_expect(!!(x), 1)
#endif
#ifndef unlikely
#define unlikely(x) __builtin_expect(!!(x), 0)
#endif
#define UNUSED(x) ((void)(x))

#ifndef ALIGN_DOWN
#define ALIGN_DOWN(val, align) (decltype(val))((val) & (~((decltype(val))((align)-1))))
#endif

#ifndef ALIGN_UP
#define ALIGN_UP(val, align) ALIGN_DOWN(((val) + ((decltype(val))(align)-1)), align)
#endif

#include "logger.h"

constexpr uint32_t SUB_CORE_PER_AICORE = 3;
namespace DAV_3510 {
    constexpr uint32_t MAX_CORE = 36;
}

struct __attribute__((aligned(64))) CbLoadArgs{
    char kernelName[64] = {'\0'};
    char soName[64] = {'\0'};
    size_t hash;
    size_t bufSize;
    char soBuf[0];
};

struct __attribute__((aligned(64))) AicpuCtxArgs{
    char kernelName[64] = {'\0'};
    char soName[64] = {'\0'};
    void *cbData;
    uint32_t aicpuDim;
    AicCtx *ctx;
    uint32_t flags;
#ifdef ENABLE_PLATFORM_A3
    uint64_t regBaseAddr;
#endif

#ifdef ENABLE_PLATFORM_A5
    uint64_t regsAddr[DAV_3510::MAX_CORE * 3];
#endif
    // Direct pass-through avoids encoding a runtime device pointer in the
    // serialized callback blob and keeps that blob's layout device-independent.
    void *condRegion = nullptr;
    /* Graph identity stamped into every AICPU/AICore profile event.
     * Set by mega_launch_aicpu from aclrtLaunchMegaWithGraphId's graphId
     * parameter; read by testFunc to initialize g_lctx.graphId.
     * 0 = legacy/unset; 1 = target; 2 = draft (convention). */
    uint64_t graphId = 0;
    // Optional profile transfer buffers. Used only with HOST_EXPORT; appending
    // these fields preserves offsets consumed by older AICPU manager binaries.
    void *profileEvents = nullptr;
    uint64_t *profileCounts = nullptr;
    uint32_t kernel_type;
};

struct set_aic_id_arg {
    uint32_t aic_id;
};
struct set_dev_id_arg {
    uint32_t dev_id;
};
#define IOCTRL_SET_DEV_ID _IOWR('D', 11, set_dev_id_arg)
#define IOCTRL_SET_AIC_ID _IOWR('D', 12, set_aic_id_arg)

struct __attribute__((aligned(64))) PreloadDesc {
    bool needPreload = false; // 算子是否预加载
    bool notifyAll = false;   // 通知所有tile还是通知单个tile
    int nextPreload = 0;  // 下一个预加载算子id的增量， 如op12要预加载op15，则nextPreload=3; 而0表示后续无预加载算子
};
#endif

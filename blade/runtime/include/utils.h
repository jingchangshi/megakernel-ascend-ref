#pragma once

// Pre-dispatch has two events per eligible tile: early notification and
// actual completion. Both AICore and AICPU must use the same ring protocol.
#if defined(ENABLE_PRE_DISPATCH) && !defined(LOAD_BALANCE)
#define LOAD_BALANCE
#endif

#include <string>
#include <ostream>
#include <cstdint>

#if !defined(__CCE_AICORE__) && !defined(__gm__)
#define __gm__
#endif

#define MEGA_MAX_AIC_CTX_SIZE (2UL<<20)
// BS=1场景大小作为默认值，后续超出会重新分配
#define MEGA_DEFAULT_CB_CTX_SIZE (4UL<<20)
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
#define TASK_RING_SIZE 128
#define MAX_BYTE_SIZE (168960)  // 每个ringbuffer最大空间占用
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

#define COUNTER_DEP_MAX_NUM 768
#define MY_COUNTER_MAX_NUM 8

// 同步信息: 每个 tile 一个 CounterSyncInfo
// 同步: AI Core 自旋等待 *myCounter == 0
// 通知: AI Core 对出边计数器 atomic_sub(depList[i], 1)
struct __attribute__((aligned(64))) CounterSyncInfo {
    uint16_t myCount;
    __gm__ uint8_t *myCounter[MY_COUNTER_MAX_NUM];      // 指向 counters[tileGlobal], 自身节点+虚拟节点
    uint16_t depCount;                                  // 出边数
    uint16_t skipPreDispatch;
    uint16_t nextTileSkipPreDispatch;
    __gm__ uint8_t *depList[COUNTER_DEP_MAX_NUM];       // 指向 dst 计数器的指针列表
};

struct __attribute__((aligned(64))) TaskEle {
    uint16_t opId;
    uint16_t tileId;
    uint16_t tileCnt;
    uint8_t taskMode = 0; // default mode
    uint8_t opType = 0; // aic/aiv/mix
    __gm__ void* scoreboradPtr = nullptr; // 存储下发核的cid
    __gm__ void *data = nullptr; // args ptr
    __gm__ struct CounterSyncInfo *dependInfo = nullptr;
    TaskEle() = default;
    TaskEle(uint16_t opIdIN, uint16_t tileIdIn, uint16_t tileCntIn): opId(opIdIN), tileId(tileIdIn), tileCnt(tileCntIn){};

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
    struct OpCtx opCtx[0];
};

enum MegaProfileFlags : uint32_t {
    MEGA_PROFILE_AICPU = 1U << 0,
    MEGA_PROFILE_AICORE = 1U << 1,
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

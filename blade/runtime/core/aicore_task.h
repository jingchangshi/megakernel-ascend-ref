/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */

#pragma once

#include "kernel_operator.h"
#include "mk_sync.h"
#include "utils.h"

#ifdef __AIV__
#define KERNEL_ENTRY(x) x##_0_mix_aiv
#else
#define KERNEL_ENTRY(x) x##_0_mix_aic
#endif

inline[aicore] uint32_t LogicalBlockIndex()
{
#if defined(__AIV__) && defined(__MIX__)
    return get_block_idx() * get_subblockdim() + get_subblockid() + get_block_num();
#else
    return get_block_idx();
#endif
}

// Bring both halves of an AscendC MIX task together before entering the
// operator.  This mirrors TD's mix_task_sync(): AIV0/AIV1 publish event 15 and
// wait for event 14, while AIC waits for 15 and publishes 14.
inline[aicore] void MixTaskSync()
{
    pipe_barrier(PIPE_ALL);
#ifdef __AIV__
    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(15);
    AscendC::CrossCoreWaitFlag<2, PIPE_S>(14);
#else
    AscendC::CrossCoreWaitFlag<2, PIPE_S>(15);
    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(14);
#endif
    pipe_barrier(PIPE_ALL);
}

inline[aicore] void AddMetricStatistic(__gm__ struct Metrics *m, uint16_t opId, uint16_t tileId, int64_t t1)
{
    if (m == nullptr) {
        return;
    }
    int taskCnt = m->taskCount;
    if (taskCnt < AICORE_MAX_EVENT_NUMS) {
        __gm__ struct TaskStat *taskStat = &(m->tasks[taskCnt]);
        taskStat->opId = opId;
        taskStat->tileId = tileId;
        taskStat->execStart = t1;
        taskStat->execEnd = get_sys_cnt();
        m->taskCount = taskCnt + 1;
    }
}

inline[aicore] void FlushMetricStatistic(__gm__ struct Metrics *metrics)
{
    __gm__ volatile Metrics *m = (__gm__ volatile Metrics *)(metrics);
    if (m == nullptr) {
        return;
    }
    uint32_t cnt = m->taskCount;
    volatile __gm__ struct TaskStat *taskBase = m->tasks;
    for (uint32_t i = 0; i < cnt; i++) {
        dcci(&taskBase[i], SINGLE_CACHE_LINE, CACHELINE_OUT);
    }
    m->isMetricStop = 1;
    dcci(m, SINGLE_CACHE_LINE, CACHELINE_OUT);
}

inline[aicore] void notifyDownstream(__gm__ struct CounterSyncInfo *info, uint16_t depCount,
    __gm__ uint8_t *countersBase)
{
    __gm__ uint32_t *depList = reinterpret_cast<__gm__ uint32_t *>(countersBase + info->depListOffset);
#ifdef ENABLE_PLATFORM_A5
    // Typed scalar atomics publish directly to GM without per-counter flushes.
    for (int i = 0; i < depCount; ++i) {
        atomicAdd(reinterpret_cast<__gm__ int32_t *>(countersBase + depList[i]), int32_t{-1});
    }
#else
    set_atomic_none();
    set_atomic_add();
    set_atomic_s32();
    for (int i = 0; i < depCount; ++i) {
        __gm__ uint8_t *dst = countersBase + depList[i];
        // Preserve C220's raw-address form with s32 selected above. The
        // typed-pointer overload regresses downstream notifications on A3.
        st_atomic(-1, dst);
        dcci((__gm__ int32_t *)dst, SINGLE_CACHE_LINE, CACHELINE_OUT);
        __asm__ __volatile__("");
    }
    set_atomic_none();
#endif
}

using TritonFunc = void (*)(
    GM_ADDR, GM_ADDR, int64_t, int64_t, int64_t,
    GM_ADDR, GM_ADDR, int64_t, int64_t, int64_t,
    __gm__ int64_t *, __gm__ int64_t *, int64_t, int64_t, int64_t,
    int32_t, int32_t);
using AscendCFunc = void (*)(__gm__ uint8_t *, __gm__ uint8_t *, uint16_t, uint16_t);
using AscendCFuncSync = void (*)(__gm__ uint8_t *, __gm__ uint8_t *, uint16_t, uint16_t, MkSyncCtx);

// Per-lane execution state. Scheduler transport is supplied by the owner:
// dynamic lanes carry COND pointers; fixed queues leave them null.
struct TileExecutionState {
    TaskEle task{};
    __gm__ uint8_t *countersBase{nullptr};
    __gm__ int32_t *condAddr{nullptr};
    uint64_t *lastCondPtr{nullptr};
    bool bypassSync{false};
    bool hasSyncInfo{false};
    uint16_t nextTileSkipPreDispatch{0};
    uint16_t depCount{0};
    __gm__ CounterSyncInfo *syncInfo{nullptr};
    uint64_t kernelStart{0};
    uint64_t dispatchTicks{0};
};

// Metadata needed to invoke either device-function ABI after dependency wait.
struct TileInvocation {
    uintptr_t func;
    __gm__ uint8_t *ios;
    __gm__ uint8_t *args;
    MK_KernelType kernelType;
    uint16_t inlineSync;
};

template <bool SYNC_METADATA, bool IMMUTABLE_TASK>
inline[aicore] bool DecodeTile(__gm__ TaskEle *ringEle, TileExecutionState &state,
    uint64_t &launchMeta)
{
    auto &ele = state.task;
    // Online ring slots need refreshing; immutable A5 queues are refreshed at entry.
    if constexpr (!IMMUTABLE_TASK) {
        dcci((__gm__ void *)ringEle, SINGLE_CACHE_LINE, CACHELINE_OUT);
    }
    if constexpr (SYNC_METADATA) {
        ele.dependInfo = ringEle->dependInfo;
        // Fetch synchronization metadata while decoding the task header.
        if (ele.dependInfo != nullptr) {
            dc_preload(reinterpret_cast<__gm__ uint64_t *>(ele.dependInfo), 0);
        }
    }
    uint64_t dispatchHeader = ringEle->dispatchHeader;
    ele.opId = static_cast<uint16_t>(dispatchHeader >> 48);
    ele.tileId = static_cast<uint16_t>(dispatchHeader >> 32U);
    ele.tileCnt = static_cast<uint16_t>(dispatchHeader >> 16U);
    ele.data = ringEle->data;
    launchMeta = ringEle->launchMeta;
    return ele.opId != QUIT_OPCODE;
}

inline[aicore] TileInvocation DecodeTileInvocation(__gm__ AicCtx *ctx,
    __gm__ TaskEle *ringEle, TileExecutionState &state, uint64_t launchMeta)
{
    auto &ele = state.task;
    ele.addr = ringEle->addr;
    int64_t mixAivOffset = ringEle->mix_aiv_offset;
    uint32_t argsOffset = ringEle->args_offset;
    uint32_t tilingOffset = ringEle->tiling_offset;
    __gm__ uint8_t *ctxBase = reinterpret_cast<__gm__ uint8_t *>(ctx);
#if defined(__AIV__)
    uintptr_t func = (uintptr_t)ele.addr + mixAivOffset;
#else
    uintptr_t func = (uintptr_t)ele.addr;
#endif
#if __ENABLE_ASCENDC_PRINTF__
    AscendC::printf("enter aicore addr=%p mix_aiv_offset %p func=%p \n", ele.addr, mixAivOffset, func);
#endif
    return {func, ctxBase + argsOffset, ctxBase + tilingOffset,
        static_cast<MK_KernelType>(static_cast<uint32_t>(launchMeta)),
        static_cast<uint16_t>((launchMeta >> (32U + TASK_SYNC_INLINE_SYNC_SHIFT)) & 1U)};
}

template <bool SYNC_METADATA>
inline[aicore] void DecodeTileSync(uint64_t launchMeta, TileExecutionState &state,
    uint16_t &myCount, uint16_t &skipPreDispatch)
{
    if constexpr (SYNC_METADATA) {
        state.syncInfo = (__gm__ struct CounterSyncInfo *)state.task.dependInfo;
        state.hasSyncInfo = (state.syncInfo != nullptr);
        if (state.hasSyncInfo) {
            const uint32_t syncMeta = static_cast<uint32_t>(launchMeta >> 32U);
            myCount = syncMeta & TASK_SYNC_MY_COUNT_MASK;
            state.depCount = (syncMeta >> TASK_SYNC_DEP_COUNT_SHIFT) & TASK_SYNC_DEP_COUNT_MASK;
            skipPreDispatch = (syncMeta >> TASK_SYNC_SKIP_SHIFT) & 1U;
            state.nextTileSkipPreDispatch = (syncMeta >> TASK_SYNC_NEXT_SKIP_SHIFT) & 1U;
        } else {
            myCount = 0;
            skipPreDispatch = 0;
            state.nextTileSkipPreDispatch = 0;
            state.depCount = 0;
        }
    }
}

template <bool PROFILE_AICORE, bool SAMPLE_COSTS, bool WAIT_FROM_GM, bool SYNC_METADATA>
inline[aicore] uint64_t WaitForTile(TileExecutionState &state, __gm__ Metrics *metrics,
    uint16_t myCount, uint16_t skipPreDispatch)
{
    uint64_t waitTicks = 0;
    if constexpr (WAIT_FROM_GM) {
        // Do not carry a private dependency context across C310 operator calls.
        uint64_t waitStart = 0;
        if constexpr (PROFILE_AICORE || SAMPLE_COSTS) {
            waitStart = get_sys_cnt();
        }
        for (uint16_t i = 0; i < ((skipPreDispatch == 0) ? myCount : 0); ++i) {
            auto *counter = reinterpret_cast<__gm__ int32_t *>(
                state.countersBase + state.syncInfo->myCounter[i]);
            while (AscendC::ReadGmByPassDCache(counter) != 0) {}
        }
        if constexpr (PROFILE_AICORE) {
            AddMetricStatistic(metrics, state.task.opId, 8888, waitStart);
        }
        if constexpr (SAMPLE_COSTS) {
            waitTicks = get_sys_cnt() - waitStart;
        }
        if constexpr (SYNC_METADATA) {
            // No metadata means only NotifyScheduler publishes the final +2.
            if (state.hasSyncInfo && state.lastCondPtr != nullptr && state.nextTileSkipPreDispatch == 0) {
                MK_ATOMIC_ADD_S32(state.condAddr, 1);
            }
        }
    }
    return waitTicks;
}

template <bool SYNC_METADATA, bool WAIT_FROM_GM>
inline[aicore] MkSyncCtx BuildTileSyncCtx(TileExecutionState &state,
    uint16_t myCount, uint16_t skipPreDispatch, uint16_t inlineSync)
{
    MkSyncCtx syncCtx{};
    if constexpr (SYNC_METADATA && !WAIT_FROM_GM) {
        if (state.hasSyncInfo) {
            syncCtx.myCount = (skipPreDispatch == 0) ? myCount : 0;
            for (uint16_t i = 0; i < syncCtx.myCount; ++i) {
                syncCtx.myCounters[i] = reinterpret_cast<__gm__ int32_t *>(
                    state.countersBase + state.syncInfo->myCounter[i]);
            }
            syncCtx.nextTileSkipPreDispatch = state.nextTileSkipPreDispatch;
            // Wrapper-only hint; inline operators retain their original wait ABI.
            if (state.bypassSync && !inlineSync) {
                syncCtx.nextTileSkipPreDispatch |= MK_SYNC_BYPASS_FLAG;
            }
            syncCtx.lastCondPtr = state.lastCondPtr;
            syncCtx.condAddr = state.condAddr;
        }
    }
    return syncCtx;
}

template <bool PROFILE_AICORE, bool SAMPLE_COSTS, bool WAIT_FROM_GM>
inline[aicore] uint64_t WaitForKernel(TileExecutionState &state,
    __gm__ Metrics *metrics, MkSyncCtx syncCtx)
{
    uint64_t start = 0;
    if constexpr (PROFILE_AICORE) {
        const uint64_t waitStart = get_sys_cnt();
        if constexpr (!WAIT_FROM_GM) {
            MK_SYNC_WAIT(syncCtx);
            AddMetricStatistic(metrics, state.task.opId, 8888, waitStart);
        }
        start = get_sys_cnt();
    } else {
        if constexpr (!WAIT_FROM_GM) {
            MK_SYNC_WAIT(syncCtx);
        }
        if constexpr (SAMPLE_COSTS) {
            start = get_sys_cnt();
        }
    }
    return start;
}

inline[aicore] void InvokeTriton(__gm__ AicCtx *ctx, const TileInvocation &call,
    const TileExecutionState &state, GM_ADDR usrWorkspace)
{
    TritonFunc tritonFunc = reinterpret_cast<TritonFunc>(call.func);
    int32_t tileId = state.task.tileId;
    int32_t tileCount = state.task.tileCnt;
    auto ioTensors = reinterpret_cast<__gm__ int64_t *>(call.ios);
    // A5 regbase ABI: empty lock/workspace descriptors and a contiguous IO table.
    tritonFunc((GM_ADDR)0, (GM_ADDR)0, 0, 0, 1,
        usrWorkspace, usrWorkspace, 0, 0, 1,
        ioTensors, ioTensors, 0, ctx->ioCapacity, 1, tileId, tileCount);
}

template <bool PROFILE_AICORE, bool SAMPLE_COSTS, bool WAIT_FROM_GM, bool SEPARATE_INLINE_WAIT>
inline[aicore] uint64_t ExecuteAscendCTile(const TileInvocation &call,
    TileExecutionState &state, __gm__ Metrics *metrics, MkSyncCtx syncCtx)
{
    auto *args = state.task.data != nullptr
        ? reinterpret_cast<__gm__ uint8_t *>(state.task.data) : call.args;
    if (!call.inlineSync) {
        AscendCFunc func = reinterpret_cast<AscendCFunc>(call.func);
        const uint64_t start = WaitForKernel<PROFILE_AICORE, SAMPLE_COSTS, WAIT_FROM_GM>(state, metrics, syncCtx);
        if ((static_cast<uint32_t>(call.kernelType) & OP_TYPE_MASK) == static_cast<uint32_t>(MK_KernelType::MIX)) {
            MixTaskSync();
        }
        func(call.ios, args, state.task.tileId, state.task.tileCnt);
        return start;
    }
    if constexpr (SEPARATE_INLINE_WAIT || SAMPLE_COSTS) {
        const uint64_t waitStart = get_sys_cnt();
        if constexpr (!WAIT_FROM_GM) {
            MK_SYNC_WAIT(syncCtx);
        }
        if constexpr (PROFILE_AICORE && !WAIT_FROM_GM) {
            AddMetricStatistic(metrics, state.task.opId, 8888, waitStart);
        }
        syncCtx.myCount = 0;
    }
    if ((static_cast<uint32_t>(call.kernelType) & OP_TYPE_MASK) == static_cast<uint32_t>(MK_KernelType::MIX)) {
        MixTaskSync();
    }
    const uint64_t start = get_sys_cnt();
    AscendCFuncSync func = reinterpret_cast<AscendCFuncSync>(call.func);
    if constexpr (SEPARATE_INLINE_WAIT) {
        // The wrapper finished waiting; avoid private C310 context materialization.
        func(call.ios, args, state.task.tileId, state.task.tileCnt, MkSyncCtx{});
    } else {
        func(call.ios, args, state.task.tileId, state.task.tileCnt, syncCtx);
    }
    return start;
}

// Decode, wait and execute retain the same order and ABI in both transports.
template <bool PROFILE_AICORE, bool SYNC_METADATA, bool SAMPLE_COSTS = false,
    bool SEPARATE_INLINE_WAIT = false, bool IMMUTABLE_TASK = false>
inline[aicore] bool ExecuteTile(__gm__ AicCtx *ctx, __gm__ TaskEle *ringEle,
    __gm__ Metrics *metrics, TileExecutionState &state, uint64_t dispatchStart)
{
    uint64_t launchMeta = 0;
    if (!DecodeTile<SYNC_METADATA, IMMUTABLE_TASK>(ringEle, state, launchMeta)) {
        return false;
    }
    const auto call = DecodeTileInvocation(ctx, ringEle, state, launchMeta);
    uint16_t myCount = 0;
    uint16_t skipPreDispatch = 0;
    DecodeTileSync<SYNC_METADATA>(launchMeta, state, myCount, skipPreDispatch);
    if constexpr (PROFILE_AICORE) {
        pipe_barrier(PIPE_ALL);
        AddMetricStatistic(metrics, state.task.opId, 7777, dispatchStart);
    }
#ifdef ENABLE_PLATFORM_A5
    constexpr bool waitFromGm = SEPARATE_INLINE_WAIT;
#else
    constexpr bool waitFromGm = false;
#endif
    const uint64_t waitTicks = WaitForTile<PROFILE_AICORE, SAMPLE_COSTS, waitFromGm, SYNC_METADATA>(
        state, metrics, myCount, skipPreDispatch);
    MkSyncCtx syncCtx = BuildTileSyncCtx<SYNC_METADATA, waitFromGm>(state, myCount, skipPreDispatch, call.inlineSync);
    uint64_t dispatchTicks = 0;
    if constexpr (SAMPLE_COSTS) {
        dispatchTicks = get_sys_cnt() - dispatchStart - waitTicks;
    }
    uint64_t start = 0;
    if (static_cast<uint32_t>(call.kernelType) & TRITON_FLAG) {
        GM_ADDR usrWorkspace = (GM_ADDR)(ctx->workspace);
        start = WaitForKernel<PROFILE_AICORE, SAMPLE_COSTS, waitFromGm>(state, metrics, syncCtx);
        InvokeTriton(ctx, call, state, usrWorkspace);
    } else {
        start = ExecuteAscendCTile<PROFILE_AICORE, SAMPLE_COSTS, waitFromGm, SEPARATE_INLINE_WAIT>(
            call, state, metrics, syncCtx);
    }
    pipe_barrier(PIPE_ALL);
    if constexpr (PROFILE_AICORE) {
        AddMetricStatistic(metrics, state.task.opId, state.task.tileId, start);
    }
    state.kernelStart = start;
    state.dispatchTicks = dispatchTicks;
    return true;
}

// Common scoreboard publication and optional compact HBM sampling. Scheduler
// completion, if any, is published by its loop before downstream notification.
template <bool PROFILE_AICORE, bool SAMPLE_COSTS = false>
inline[aicore] void PublishTile(__gm__ AicCtx *ctx, TileExecutionState &state,
    __gm__ Metrics *metrics, uint64_t sampleIndex = 0)
{
    if (state.depCount > 0) {
        if constexpr (PROFILE_AICORE) {
            uint64_t start = get_sys_cnt();
            notifyDownstream(state.syncInfo, state.depCount, state.countersBase);
            AddMetricStatistic(metrics, state.task.opId, 9999, start);
        } else {
            notifyDownstream(state.syncInfo, state.depCount, state.countersBase);
        }
    }
    if constexpr (SAMPLE_COSTS) {
        auto *samples = reinterpret_cast<__gm__ StaticTileCost *>(ctx->profSts);
        volatile __gm__ StaticTileCost *slot = &samples[sampleIndex];
        slot->ticks = state.dispatchTicks + get_sys_cnt() - state.kernelStart;
        dcci((__gm__ void *)slot, SINGLE_CACHE_LINE, CACHELINE_OUT);
    }
}

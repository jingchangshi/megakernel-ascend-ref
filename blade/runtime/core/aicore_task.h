#pragma once

#include "kernel_operator.h"
#include "mk_sync.h"
#include "utils.h"

#ifdef __AIV__
#define KERNEL_ENTRY(x) x##_0_mix_aiv
#else
#define KERNEL_ENTRY(x) x##_0_mix_aic
#endif

inline[aicore] uint32_t LogicalBlockIndex() {
#if defined(__AIV__) && defined(__MIX__)
    return get_block_idx() * get_subblockdim() + get_subblockid() + get_block_num();
#else
    return get_block_idx();
#endif
}

inline[aicore] void AddMetricStatistic(__gm__ struct Metrics *m, uint16_t opId, uint16_t tileId, int64_t t1) {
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

inline[aicore] void FlushMetricStatistic(__gm__ struct Metrics *metrics) {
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
    __gm__ uint8_t *countersBase) {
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

#ifdef ENABLE_PLATFORM_A5
// The current A5 regbase backend disables FFTS and lowers each rank-1 memref
// to (allocated, aligned, offset, size, stride), followed by tile id/count.
// This is the DEVICE-function ABI, not the global kernel launch ABI.
using TritonFunc = void (*)(
    GM_ADDR, GM_ADDR, int64_t, int64_t, int64_t,
    GM_ADDR, GM_ADDR, int64_t, int64_t, int64_t,
    __gm__ int64_t *, __gm__ int64_t *, int64_t, int64_t, int64_t,
    int32_t, int32_t);
#else
using TritonFunc = void (*)(uint64_t, GM_ADDR, __gm__ int64_t *, int32_t, int32_t);
#endif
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

// Decode, wait and execute one tile using the existing operator ABI. Profiling
// and metadata specializations are independent of the owning scheduler loop.
template <bool PROFILE_AICORE, bool SYNC_METADATA, bool SAMPLE_COSTS = false,
    bool SEPARATE_INLINE_WAIT = false, bool IMMUTABLE_TASK = false>
inline[aicore] bool ExecuteTile(__gm__ AicCtx *ctx, __gm__ TaskEle *ringEle,
    __gm__ Metrics *metrics, TileExecutionState &state, uint64_t t9) {
    auto &ele = state.task;
    auto &hasSyncInfo = state.hasSyncInfo;
    auto &nextTileSkipPreDispatch = state.nextTileSkipPreDispatch;
    auto &depCount = state.depCount;
    auto &localSyncInfo = state.syncInfo;
    const auto countersBase = state.countersBase;
    const auto condAddr = state.condAddr;
    const bool bypassSync = state.bypassSync;
    uint16_t myCount = 0;
    uint16_t skipPreDispatch = 0;
    // Dynamic ring slots have an online writer and must be refreshed. A5
    // static descriptors are immutable throughout a launch; that entry
    // refreshes its data cache once before loading any context or task.
    if constexpr (!IMMUTABLE_TASK)
        dcci((__gm__ void *)ringEle, SINGLE_CACHE_LINE, CACHELINE_OUT);
    if constexpr (SYNC_METADATA) {
        ele.dependInfo = ringEle->dependInfo;
        // 预取 CounterSyncInfo: 此刻刚从 ring 取到 dependInfo 指针, 但要到后面的 syncCounter/
        // notifyDownstream 才真正读 myCounter/depList. 提前 dc_preload 把该 cacheline 拉进 data
        // cache, 与后续 syncMeta 解码/skip 判断/kernel 执行重叠, 隐藏 GM 取数延迟.
        if (ele.dependInfo != nullptr) {
            dc_preload(reinterpret_cast<__gm__ uint64_t *>(ele.dependInfo), 0);
        }
    }
    uint64_t dispatchHeader = ringEle->dispatchHeader;
    ele.opId = static_cast<uint16_t>(dispatchHeader >> 48);
    ele.tileId = static_cast<uint16_t>(dispatchHeader >> 32U);
    ele.tileCnt = static_cast<uint16_t>(dispatchHeader >> 16U);
    ele.data = ringEle->data;
    uint64_t launchMeta = ringEle->launchMeta;
    if (ele.opId == QUIT_OPCODE) {
        return false;
    }

    // Read packed TaskEle metadata before dependency wait; both transports
    // use the same cacheline and avoid a second OpCtx lookup.
    ele.addr = ringEle->addr;
    int64_t mixAivOffset = ringEle->mix_aiv_offset;
    uint32_t argsOffset = ringEle->args_offset;
    uint32_t tilingOffset = ringEle->tiling_offset;
    MK_KernelType kernelType = static_cast<MK_KernelType>(static_cast<uint32_t>(launchMeta));

    uint16_t tileId = ele.tileId;
    uint16_t tileCnt = ele.tileCnt;
    int32_t tileid = tileId;
    int32_t tilecnt = tileCnt;

    __gm__ uint8_t *ctxBase = reinterpret_cast<__gm__ uint8_t *>(ctx);
    __gm__ uint8_t *ios = ctxBase + argsOffset;
    __gm__ uint8_t *args = ctxBase + tilingOffset;
#if defined(__AIV__)
    uintptr_t func = (uintptr_t)ele.addr + mixAivOffset;
#else
    uintptr_t func = (uintptr_t)ele.addr;
#endif
#if __ENABLE_ASCENDC_PRINTF__
    AscendC::printf("enter aicore addr=%p mix_aiv_offset %p func=%p \n", ele.addr, mixAivOffset, func);
#endif
    // Preserve the kernel ABI even without dependency/pre-notify metadata.
    const uint16_t inlineSync = (launchMeta >> (32U + TASK_SYNC_INLINE_SYNC_SHIFT)) & 1U;
    if constexpr (SYNC_METADATA) {
        localSyncInfo = (__gm__ struct CounterSyncInfo *)ele.dependInfo;
        hasSyncInfo = (localSyncInfo != nullptr);
        if (hasSyncInfo) {
            // syncMeta rides in launchMeta high 32 bits (per-tile, packed by host
            // from dependInfo via packSyncMeta). AICore no longer reads OpCtx.
            uint32_t syncMeta = static_cast<uint32_t>(launchMeta >> 32U);
            myCount = syncMeta & TASK_SYNC_MY_COUNT_MASK;
            depCount = (syncMeta >> TASK_SYNC_DEP_COUNT_SHIFT) & TASK_SYNC_DEP_COUNT_MASK;
            skipPreDispatch = (syncMeta >> TASK_SYNC_SKIP_SHIFT) & 1U;
            nextTileSkipPreDispatch = (syncMeta >> TASK_SYNC_NEXT_SKIP_SHIFT) & 1U;
        } else {
            myCount = 0;
            skipPreDispatch = 0;
            nextTileSkipPreDispatch = 0;
            depCount = 0;
        }
    }
    if constexpr (PROFILE_AICORE) {
        // 头开销
        pipe_barrier(PIPE_ALL);
        AddMetricStatistic(metrics, ele.opId, 7777, t9);
    }
#ifdef ENABLE_PLATFORM_A5
    constexpr bool waitFromGm = SEPARATE_INLINE_WAIT;
#else
    constexpr bool waitFromGm = false;
#endif
    uint64_t waitTicks = 0;
    if constexpr (waitFromGm) {
        // Keep dependency pointers in GM instead of a local MkSyncCtx
        // whose storage crosses separately compiled C310 operator calls.
        uint64_t waitStart = 0;
        if constexpr (PROFILE_AICORE || SAMPLE_COSTS)
            waitStart = get_sys_cnt();
        for (uint16_t i = 0; i < ((skipPreDispatch == 0) ? myCount : 0); ++i) {
            auto *counter = reinterpret_cast<__gm__ int32_t *>(
                countersBase + localSyncInfo->myCounter[i]);
            while (AscendC::ReadGmByPassDCache(counter) != 0) {}
        }
        if constexpr (PROFILE_AICORE)
            AddMetricStatistic(metrics, ele.opId, 8888, waitStart);
        if constexpr (SAMPLE_COSTS)
            waitTicks = get_sys_cnt() - waitStart;
        // Dynamic profiling separates the wait just like static profiling,
        // but must preserve the scheduler's pre-notify before calling the
        // operator with an empty context. Static lanes have no COND pointer.
        if constexpr (SYNC_METADATA) {
            // Tasks without synchronization metadata publish only the final
            // +2 in NotifyScheduler. Emitting +1 here as well would create a
            // third completion signal and break the scheduler handshake.
            if (hasSyncInfo && state.lastCondPtr != nullptr && nextTileSkipPreDispatch == 0)
                MK_ATOMIC_ADD_S32(condAddr, 1);
        }
    }
    MkSyncCtx syncCtx{};
    if constexpr (SYNC_METADATA && !waitFromGm) {
        if (hasSyncInfo) {
            syncCtx.myCount = (skipPreDispatch == 0) ? myCount : 0;
            for (uint16_t i = 0; i < syncCtx.myCount; i++) {
                syncCtx.myCounters[i] =
                    reinterpret_cast<__gm__ int32_t *>(countersBase + localSyncInfo->myCounter[i]);
            }
            // set_cond (nextTileSkipPreDispatch==0) 已移入 mkSyncWait: 在自旋完成后触发,
            // 保持 sync → set_cond → kernel 原始顺序. aicore 传入 &lastCond 供 mkSyncWait 递增.
            syncCtx.nextTileSkipPreDispatch = nextTileSkipPreDispatch;
            // Only the wrapper consumes this flag; existing inline operator
            // binaries keep their original wait and condition-notify ABI.
            if (bypassSync && !inlineSync)
                syncCtx.nextTileSkipPreDispatch |= MK_SYNC_BYPASS_FLAG;
            syncCtx.lastCondPtr = state.lastCondPtr;
            syncCtx.condAddr = condAddr;
        }
    }
    uint64_t t1 = 0;
    uint64_t dispatchTicks = 0;
    if constexpr (SAMPLE_COSTS)
        dispatchTicks = get_sys_cnt() - t9 - waitTicks;

    if (static_cast<uint32_t>(kernelType) & TRITON_FLAG) {
        TritonFunc tritonFunc = reinterpret_cast<TritonFunc>(func);
        GM_ADDR usrWorkspace = (GM_ADDR)(ctx->workspace);
        if constexpr (PROFILE_AICORE) {
            uint64_t t0 = get_sys_cnt();
            if constexpr (!waitFromGm)
                MK_SYNC_WAIT(syncCtx);
            if constexpr (!waitFromGm)
                AddMetricStatistic(metrics, ele.opId, 8888, t0);
            t1 = get_sys_cnt();
        } else {
            if constexpr (!waitFromGm)
                MK_SYNC_WAIT(syncCtx);
            if constexpr (SAMPLE_COSTS)
                t1 = get_sys_cnt();
        }
#ifdef ENABLE_PLATFORM_A5
        auto ioTensors = reinterpret_cast<__gm__ int64_t *>(ctxBase + argsOffset);
        // No lock/workspace storage is allocated by the current runtime;
        // these descriptors have zero extent. The IO table has ioCapacity
        // int64_t entries and uses a contiguous, zero-offset descriptor.
        tritonFunc((GM_ADDR)0, (GM_ADDR)0, 0, 0, 1,
            usrWorkspace, usrWorkspace, 0, 0, 1,
            ioTensors, ioTensors, 0, ctx->ioCapacity, 1,
            tileid, tilecnt);
#else
        tritonFunc(ctx->fftsAddr, (GM_ADDR)usrWorkspace,
            reinterpret_cast<__gm__ int64_t *>(ctxBase + argsOffset),
            tileid, tilecnt);
#endif
        pipe_barrier(PIPE_ALL);
    } else {
        if (ele.data != nullptr) {
            args = reinterpret_cast<__gm__ uint8_t *>(ele.data);
        }
        if (inlineSync) {
            if constexpr (SEPARATE_INLINE_WAIT || SAMPLE_COSTS) {
                // Traces and cost sampling exclude dependency wait from operator work;
                // ordinary inline kernels keep their Init/wait order.
                uint64_t t0 = get_sys_cnt();
                if constexpr (!waitFromGm)
                    MK_SYNC_WAIT(syncCtx);
                if constexpr (PROFILE_AICORE && !waitFromGm)
                    AddMetricStatistic(metrics, ele.opId, 8888, t0);
                syncCtx.myCount = 0;
            }
            t1 = get_sys_cnt();
            AscendCFuncSync ascendCFunc = reinterpret_cast<AscendCFuncSync>(func);
            if constexpr (SEPARATE_INLINE_WAIT) {
                // The wrapper has already completed the wait. Materializing
                // and reloading that context across C310 indirect calls can
                // fault on a later tile; the operator needs only an empty one.
                ascendCFunc(ios, args, tileId, tileCnt, MkSyncCtx{});
            } else {
                ascendCFunc(ios, args, tileId, tileCnt, syncCtx);
            }
        } else {
            AscendCFunc ascendCFunc = reinterpret_cast<AscendCFunc>(func);
            if constexpr (PROFILE_AICORE) {
                uint64_t t0 = get_sys_cnt();
                if constexpr (!waitFromGm)
                    MK_SYNC_WAIT(syncCtx);
                if constexpr (!waitFromGm)
                    AddMetricStatistic(metrics, ele.opId, 8888, t0);
                t1 = get_sys_cnt();
            } else {
                if constexpr (!waitFromGm)
                    MK_SYNC_WAIT(syncCtx);
                if constexpr (SAMPLE_COSTS)
                    t1 = get_sys_cnt();
            }
            ascendCFunc(ios, args, tileId, tileCnt);
        }
        pipe_barrier(PIPE_ALL);
    }
    if constexpr (PROFILE_AICORE) {
        AddMetricStatistic(metrics, ele.opId, ele.tileId, t1);
    }

    state.kernelStart = t1;
    state.dispatchTicks = dispatchTicks;
    return true;
}

// Common scoreboard publication and optional compact HBM sampling. Scheduler
// completion, if any, is published by its loop before downstream notification.
template <bool PROFILE_AICORE, bool SAMPLE_COSTS = false>
inline[aicore] void PublishTile(__gm__ AicCtx *ctx, TileExecutionState &state,
    __gm__ Metrics *metrics, uint64_t sampleIndex = 0) {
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

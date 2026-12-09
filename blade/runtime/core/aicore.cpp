/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */

#include "aicore_task.h"

inline[aicore] void SetStatus(__gm__ AicLocal *lctx, uint32_t val)
{
#ifdef __AIV__
    lctx->dfxSts = val | DFX_AIV_FLAG;
#else
    lctx->dfxSts = val | DFX_AIC_FLAG;
#endif
    dcci(&lctx->dfxSts, SINGLE_CACHE_LINE, CACHELINE_OUT);
    __asm__ __volatile__(""); // barrier
}

inline[aicore] uint32_t GetStatus(__gm__ AicLocal *lctx)
{
    dcci(&lctx->dfxSts, SINGLE_CACHE_LINE, CACHELINE_OUT);
    return lctx->dfxSts;
}

#ifdef ENABLE_PRE_DISPATCH
constexpr bool kPreDispatch = true;
#else
constexpr bool kPreDispatch = false;
#endif

// Each scheduler signal advances COND once. Combined publication accounts for
// both dependency-ready pre-notification and tile completion in one update.
#define COND_STEP_COMPLETION_ONLY 1
#define COND_STEP_PRE_NOTIFY_AND_COMPLETION 2

template <bool SYNC_METADATA>
inline[aicore] void NotifyScheduler(TileExecutionState &state, uint64_t &lastCond)
{
    uint32_t step = COND_STEP_COMPLETION_ONLY;
    if constexpr (SYNC_METADATA) {
        step = (!state.hasSyncInfo || state.nextTileSkipPreDispatch == 1) ?
            COND_STEP_PRE_NOTIFY_AND_COMPLETION : COND_STEP_COMPLETION_ONLY;
    }
    lastCond += step;
#ifdef ENABLE_PLATFORM_A5
    // Preserve the scalar atomic transport and its literal increments on A5.
    if (step == COND_STEP_PRE_NOTIFY_AND_COMPLETION) {
        MK_ATOMIC_ADD_S32(state.condAddr, COND_STEP_PRE_NOTIFY_AND_COMPLETION);
    } else {
        MK_ATOMIC_ADD_S32(state.condAddr, COND_STEP_COMPLETION_ONLY);
    }
#else
    set_cond(lastCond);
#endif
}

template <bool PROFILE_AICORE>
inline[aicore] void RunDynamicTaskLoop(__gm__ AicCtx *ctx, __gm__ AicLocal *lctx,
    uint32_t blockIdx)
{
    __gm__ Metrics *metrics = nullptr;
    if constexpr (PROFILE_AICORE) {
        metrics = &ctx->profSts[blockIdx];
    }
    uint64_t lastCond = 0;
    uint64_t ringIdx = 0;
    uint64_t dataMainBase = 0;
    uint32_t lastDMB = 0;
    TileExecutionState state{};
    state.countersBase = ctx->countersBase;
    state.condAddr = lctx->condAddr;
    state.lastCondPtr = &lastCond;
    SetStatus(lctx, STAGE_START_LOOP);
    do {
        __asm__ volatile("MOV %0, DATA_MAIN_BASE\n" : "+l"(dataMainBase));
    } while (dataMainBase == 0);
    AscendC::SetSyncBaseAddr(ctx->fftsAddr);
    set_atomic_none();
    while (true) {
        if (ringIdx == lastDMB) {
            __asm__ volatile("MOV %0, DATA_MAIN_BASE\n" : "+l"(dataMainBase));
            lastDMB = static_cast<uint32_t>(dataMainBase);
            continue;
        }
        uint64_t start = 0;
        if constexpr (PROFILE_AICORE) {
            start = get_sys_cnt();
        }
        auto *task = &lctx->ring[ringIdx++ & (TASK_RING_SIZE - 1)];
        if (!ExecuteTile<PROFILE_AICORE, kPreDispatch, false, PROFILE_AICORE>(
                ctx, task, metrics, state, start)) {
            break;
        }
        // Publish downstream scoreboard decrements and barrier BEFORE advertising
        // completion (+1 or +2) to the scheduler via condAddr / set_cond.
        PublishTile<PROFILE_AICORE>(ctx, state, metrics);
        if (state.depCount > 0) {
            pipe_barrier(PIPE_ALL);
        }
        NotifyScheduler<kPreDispatch>(state, lastCond);
    }
    if constexpr (PROFILE_AICORE) {
        FlushMetricStatistic(metrics);
    }
    SetStatus(lctx, STAGE_QUIT);
    while (GetStatus(lctx) != STAGE_QUIT_ACK) {
    }
}

extern "C" __global__[aicore] void KERNEL_ENTRY(pk_main)(int64_t ctxData)
{
    auto *ctx = reinterpret_cast<__gm__ AicCtx *>(ctxData);
    const uint32_t blockIdx = LogicalBlockIndex();
    auto *lctx = &ctx->local[blockIdx];
    lctx->coreID = get_coreid();
    lctx->blockID = get_block_idx();
#ifdef __AIV__
    lctx->subBlockID = get_subblockid();
#endif
    lctx->globalBlockID = blockIdx;
    dcci(lctx, SINGLE_CACHE_LINE, CACHELINE_OUT);
    set_cond(0);
    SetStatus(lctx, STAGE_START);
    while (GetStatus(lctx) != STAGE_AICPU_HS) {
    }
    SetStatus(lctx, STAGE_READY);
    if (ctx->profileFlags & MEGA_PROFILE_AICORE) {
        RunDynamicTaskLoop<true>(ctx, lctx, blockIdx);
    } else {
        RunDynamicTaskLoop<false>(ctx, lctx, blockIdx);
    }
#if __ENABLE_ASCENDC_PRINTF__
    asm __volatile__("END\n" :);
#endif
}

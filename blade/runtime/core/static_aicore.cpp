/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */

#include "aicore_task.h"

// Fixed-queue transport reads contiguous descriptors within each CSR lane.
// It shares tile execution and scoreboard publication with the dynamic loop
// and has no AICPU handshake.
template <bool PROFILE_AICORE, bool SAMPLE_COSTS = false>
inline[aicore] void RunStaticTaskLoop(__gm__ AicCtx *ctx, __gm__ StaticAicCtx *fixed,
    uint32_t blockIdx)
{
    // Consume queue pointers before SetSyncBaseAddr changes PARAM_BASE on A3.
    volatile __gm__ StaticAicCtx *view = fixed;
    auto *tasks = view->tasks;
    auto *offsets = view->offsets;
    uint64_t position = offsets[blockIdx];
    uint64_t end = offsets[blockIdx + 1];
    __gm__ Metrics *metrics = nullptr;
    if constexpr (PROFILE_AICORE) {
        metrics = &ctx->profSts[blockIdx];
    }
    TileExecutionState state{};
    state.countersBase = ctx->countersBase;
    state.bypassSync = true;
#ifdef ENABLE_PLATFORM_A3
    AscendC::SetSyncBaseAddr(ctx->fftsAddr);
#endif
    set_atomic_none();
    while (position < end) {
        uint64_t start = 0;
        if constexpr (PROFILE_AICORE || SAMPLE_COSTS) {
            start = get_sys_cnt();
        }
        auto *task = &tasks[position++];
#ifdef ENABLE_PLATFORM_A5
        constexpr bool separateInlineWait = true;
        constexpr bool immutableTask = true;
        // Start the next immutable descriptor's fetch before the current
        // tile's wait/kernel. Each descriptor occupies its own cacheline;
        // never prefetch past this lane's queue boundary.
        if (position < end) {
            dc_preload(reinterpret_cast<__gm__ uint64_t *>(&tasks[position]), 0);
        }
#else
        constexpr bool separateInlineWait = PROFILE_AICORE;
        constexpr bool immutableTask = false;
#endif
        if (!ExecuteTile<PROFILE_AICORE, true, SAMPLE_COSTS, separateInlineWait, immutableTask>(
                ctx, task, metrics, state, start)) {
            break;
        }
        PublishTile<PROFILE_AICORE, SAMPLE_COSTS>(ctx, state, metrics, position - 1);
    }
    if constexpr (PROFILE_AICORE) {
        FlushMetricStatistic(metrics);
    }
}

extern "C" __global__[aicore] void KERNEL_ENTRY(pk_static_main)(int64_t ctxData, int64_t fixedData)
{
    auto *ctx = reinterpret_cast<__gm__ AicCtx *>(ctxData);
    auto *fixed = reinterpret_cast<__gm__ StaticAicCtx *>(fixedData);
#ifdef ENABLE_PLATFORM_A5
    // The launch may follow a different graph or reuse freed addresses, and
    // logical lanes need not land on the same physical core every launch.
    // Refresh before reading even profileFlags/queue pointers. Afterwards
    // task descriptors remain read-only, so the per-tile dcci is unnecessary
    // and would discard the next-task prefetch. Counter polling still uses
    // ReadGmByPassDCache and publication keeps its original atomicAdd.
    dcci(reinterpret_cast<__gm__ uint64_t *>(ctx), ENTIRE_DATA_CACHE, CACHELINE_OUT);
#endif
    const uint32_t blockIdx = LogicalBlockIndex();
    if (ctx->profileFlags & MEGA_SAMPLE_TILE_COSTS) {
        RunStaticTaskLoop<false, true>(ctx, fixed, blockIdx);
    } else if (ctx->profileFlags & MEGA_PROFILE_AICORE) {
        RunStaticTaskLoop<true>(ctx, fixed, blockIdx);
    } else {
        RunStaticTaskLoop<false>(ctx, fixed, blockIdx);
    }
#if __ENABLE_ASCENDC_PRINTF__
    asm __volatile__("END\n" :);
#endif
}

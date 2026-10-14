#include "aicore_task.h"

// Fixed-queue transport owns only CSR iteration. It shares tile execution and
// scoreboard publication with the dynamic loop and has no AICPU handshake.
template <bool PROFILE_AICORE, bool SAMPLE_COSTS = false>
inline[aicore] void RunStaticTaskLoop(__gm__ AicCtx *ctx, __gm__ StaticAicCtx *fixed,
    uint32_t blockIdx) {
    // Consume queue pointers before SetSyncBaseAddr changes PARAM_BASE on A3.
    volatile __gm__ StaticAicCtx *view = fixed;
    auto *tasks = view->tasks;
    auto *tiles = view->tiles;
    auto *offsets = view->offsets;
    uint64_t position = offsets[blockIdx], end = offsets[blockIdx + 1];
    __gm__ Metrics *metrics = nullptr;
    if constexpr (PROFILE_AICORE)
        metrics = &ctx->profSts[blockIdx];
    TileExecutionState state{};
    state.countersBase = ctx->countersBase;
    state.bypassSync = true;
#ifdef ENABLE_PLATFORM_A3
    AscendC::SetSyncBaseAddr(ctx->fftsAddr);
#endif
    set_atomic_none();
    while (position < end) {
        uint64_t start = 0;
        if constexpr (PROFILE_AICORE || SAMPLE_COSTS)
            start = get_sys_cnt();
        auto *task = &tasks[tiles[position++]];
#ifdef ENABLE_PLATFORM_A5
        constexpr bool separateInlineWait = true;
#else
        constexpr bool separateInlineWait = PROFILE_AICORE;
#endif
        if (!ExecuteTile<PROFILE_AICORE, true, SAMPLE_COSTS, separateInlineWait>(
                ctx, task, metrics, state, start))
            break;
        PublishTile<PROFILE_AICORE, SAMPLE_COSTS>(ctx, state, metrics, position - 1);
    }
    if constexpr (PROFILE_AICORE)
        FlushMetricStatistic(metrics);
}

extern "C" __global__[aicore] void KERNEL_ENTRY(pk_static_main)(int64_t ctxData, int64_t fixedData) {
    auto *ctx = reinterpret_cast<__gm__ AicCtx *>(ctxData);
    auto *fixed = reinterpret_cast<__gm__ StaticAicCtx *>(fixedData);
    const uint32_t blockIdx = LogicalBlockIndex();
    if (ctx->profileFlags & MEGA_SAMPLE_TILE_COSTS)
        RunStaticTaskLoop<false, true>(ctx, fixed, blockIdx);
    else if (ctx->profileFlags & MEGA_PROFILE_AICORE)
        RunStaticTaskLoop<true>(ctx, fixed, blockIdx);
    else
        RunStaticTaskLoop<false>(ctx, fixed, blockIdx);
#if __ENABLE_ASCENDC_PRINTF__
    asm __volatile__("END\n" :);
#endif
}

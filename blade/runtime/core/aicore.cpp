#include "kernel_operator.h"
#include "utils.h"
#include "mk_sync.h"

#ifdef __AIV__
#define KERNEL_ENTRY(x) x##_0_mix_aiv
#else
#define KERNEL_ENTRY(x) x##_0_mix_aic
#endif

#if defined(__MIX__) && defined(__AIV__)
#define BlockIdx __v_blockIdx
#endif
[[block_local]] int BlockIdx;

inline [aicore] void SetStatus(__gm__ AicLocal *lctx, uint32_t val)
{
#ifdef __AIV__
    lctx->dfxSts = val | DFX_AIV_FLAG;
#else
    lctx->dfxSts = val | DFX_AIC_FLAG;
#endif
    dcci(&lctx->dfxSts, SINGLE_CACHE_LINE, CACHELINE_OUT);
    __asm__ __volatile__("");  // barrier
}

inline [aicore] uint32_t GetStatus(__gm__ AicLocal *lctx)
{
    dcci(&lctx->dfxSts, SINGLE_CACHE_LINE, CACHELINE_OUT);
    return lctx->dfxSts;
}

inline [aicore] void AddMetricStatistic(__gm__ struct Metrics *m, uint16_t opId, uint16_t tileId, int64_t t1)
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

inline [aicore] void FlushMetricStatistic(__gm__ struct Metrics *metrics)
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

inline [aicore] void notifyDownstream(__gm__ struct CounterSyncInfo *info, uint16_t depCount,
                                       __gm__ uint8_t *countersBase)
{
    __gm__ uint32_t *depList = reinterpret_cast<__gm__ uint32_t *>(
       countersBase + info->depListOffset);
#ifdef ENABLE_PLATFORM_A5
    for (int i = 0; i < depCount; ++i) {
        atomicAdd((__gm__ int32_t *)(countersBase + depList[i]), -1);
    }
#else
    set_atomic_none();
    set_atomic_add();
    set_atomic_s32();
    for (int i = 0; i < depCount; ++i) {
        __gm__ uint8_t *dst = countersBase + depList[i];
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

template <bool PROFILE_AICORE>
inline [aicore] void RunTaskLoop(__gm__ AicCtx *ctx, __gm__ AicLocal *lctx)
{
    __gm__ Metrics *metrics = nullptr;
    if constexpr (PROFILE_AICORE) {
        metrics = &(ctx->profSts)[BlockIdx];
    }

    uint64_t lastCond = 0;
    uint64_t ringIdx = 0;
    uint32_t lastDMB = 0;

#if defined(ENABLE_PRE_DISPATCH)
    bool hasSyncInfo = false;
    uint16_t myCount = 0;
    uint16_t skipPreDispatch = 0;
    uint16_t nextTileSkipPreDispatch = 0;
    uint16_t depCount = 0;
    __gm__ struct CounterSyncInfo *localSyncInfo = nullptr;
    // counters 首地址在整个运行期不变, 提升至循环外读取一次. CounterSyncInfo.myCounter/depList
    // 存的是相对此地址的字节偏移, 在 syncCounter/notifyDownstream 中重建绝对地址.
    __gm__ uint8_t *countersBase = ctx->countersBase;
#endif

    TaskEle ele;
    SetStatus(lctx, STAGE_START_LOOP);
    uint64_t dataMainBaseVal = 0;
    do {
        __asm__ volatile("MOV %0, DATA_MAIN_BASE\n" : "+l"(dataMainBaseVal));
    } while (dataMainBaseVal == 0);

    AscendC::SetSyncBaseAddr(ctx->fftsAddr);
    set_atomic_none();
    __gm__ int32_t *condAddr = lctx->condAddr;
    while (true) {
        if (ringIdx == lastDMB) {
            __asm__ volatile("MOV %0, DATA_MAIN_BASE\n" : "+l"(dataMainBaseVal));
            lastDMB = (uint32_t)dataMainBaseVal;
            continue;
        }
		uint64_t t9 = 0;
        if constexpr (PROFILE_AICORE) {
            t9 = get_sys_cnt();
        }
        uint64_t idx = ringIdx & (TASK_RING_SIZE - 1);
        ringIdx++;
        dcci((__gm__ void *)&lctx->ring[idx], SINGLE_CACHE_LINE, CACHELINE_OUT);
        __gm__ TaskEle *ringEle = &lctx->ring[idx];
#if defined(ENABLE_PRE_DISPATCH)
        ele.dependInfo = ringEle->dependInfo;
        // 预取 CounterSyncInfo: 此刻刚从 ring 取到 dependInfo 指针, 但要到后面的 syncCounter/
        // notifyDownstream 才真正读 myCounter/depList. 提前 dc_preload 把该 cacheline 拉进 data
        // cache, 与后续 syncMeta 解码/skip 判断/kernel 执行重叠, 隐藏 GM 取数延迟.
        if (ele.dependInfo != nullptr) {
            dc_preload(reinterpret_cast<__gm__ uint64_t *>(ele.dependInfo), 0);
        }
#endif
        uint64_t dispatchHeader = ringEle->dispatchHeader;
        ele.opId = static_cast<uint16_t>(dispatchHeader >> 48);
        ele.tileId = static_cast<uint16_t>(dispatchHeader >> 32U);
        ele.tileCnt = static_cast<uint16_t>(dispatchHeader >> 16U);
        ele.data = ringEle->data;
        uint64_t launchMeta = ringEle->launchMeta;
        if (ele.opId == QUIT_OPCODE) {
            break;
        }

        // Op metadata lives in the ring cacheline (TaskEle.addr/..., refreshed by
        // the dcci above). Read it before waiting on pre-dispatch dependencies so
        // any latency hides behind the producer wait; AICore no longer fetches OpCtx.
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
#if defined(ENABLE_PRE_DISPATCH)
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
#endif
        if constexpr (PROFILE_AICORE) {
            // 头开销
            pipe_barrier(PIPE_ALL);
            AddMetricStatistic(metrics, ele.opId, 7777, t9);
        }
        MkSyncCtx syncCtx{};
#if defined(ENABLE_PRE_DISPATCH)
        if (hasSyncInfo) {
            syncCtx.myCount = (skipPreDispatch == 0) ? myCount : 0;
            for (uint16_t i = 0; i < syncCtx.myCount; i++) {
                syncCtx.myCounters[i] =
                    reinterpret_cast<__gm__ int32_t *>(countersBase + localSyncInfo->myCounter[i]);
            }
            // set_cond (nextTileSkipPreDispatch==0) 已移入 mkSyncWait: 在自旋完成后触发,
            // 保持 sync → set_cond → kernel 原始顺序. aicore 传入 &lastCond 供 mkSyncWait 递增.
            syncCtx.nextTileSkipPreDispatch = nextTileSkipPreDispatch;
            syncCtx.lastCondPtr = &lastCond;
            syncCtx.condAddr = condAddr;
        }
#endif
        uint64_t t1 = 0;

        if (static_cast<uint32_t>(kernelType) & TRITON_FLAG) {
            TritonFunc tritonFunc = reinterpret_cast<TritonFunc>(func);
            GM_ADDR usrWorkspace = (GM_ADDR)(ctx->workspace);
            if constexpr (PROFILE_AICORE) {
                uint64_t t0 = get_sys_cnt();
                MK_SYNC_WAIT(syncCtx);
                AddMetricStatistic(metrics, ele.opId, 8888, t0);
                t1 = get_sys_cnt();
            } else {
                MK_SYNC_WAIT(syncCtx);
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
                t1 = get_sys_cnt();
                AscendCFuncSync ascendCFunc = reinterpret_cast<AscendCFuncSync>(func);
                ascendCFunc(ios, args, tileId, tileCnt, syncCtx);
            } else {
                AscendCFunc ascendCFunc = reinterpret_cast<AscendCFunc>(func);
                if constexpr (PROFILE_AICORE) {
                    uint64_t t0 = get_sys_cnt();
                    MK_SYNC_WAIT(syncCtx);
                    AddMetricStatistic(metrics, ele.opId, 8888, t0);
                    t1 = get_sys_cnt();
                } else {
                    MK_SYNC_WAIT(syncCtx);
                }
                ascendCFunc(ios, args, tileId, tileCnt);
            }
            pipe_barrier(PIPE_ALL);
        }
        if constexpr (PROFILE_AICORE) {
            AddMetricStatistic(metrics, ele.opId, ele.tileId, t1);
        }

#if defined(ENABLE_PRE_DISPATCH)
        if (!hasSyncInfo || nextTileSkipPreDispatch == 1) {
            lastCond += 2;
#ifdef ENABLE_PLATFORM_A5
            atomicAdd(condAddr, 2);
#else
            set_cond(lastCond);
#endif
        } else {
            ++lastCond;
#ifdef ENABLE_PLATFORM_A5
            atomicAdd(condAddr, 1);
#else
            set_cond(lastCond);
#endif
        }
        if (depCount > 0) {
            if constexpr (PROFILE_AICORE) {
                uint64_t t2 = get_sys_cnt();
                notifyDownstream(localSyncInfo, depCount, countersBase);
                AddMetricStatistic(metrics, ele.opId, 9999, t2);
            } else {
                notifyDownstream(localSyncInfo, depCount, countersBase);
            }
        }
#else
        ++lastCond;
#ifdef ENABLE_PLATFORM_A5
        atomicAdd(condAddr, 1);
#else
        set_cond(lastCond);
#endif
#endif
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
    auto ctx = (__gm__ AicCtx *)ctxData;

#if defined(__AIV__) and defined(__MIX__)
    BlockIdx = get_block_idx() * get_subblockdim() + get_subblockid() + get_block_num();
#else
    BlockIdx = get_block_idx();
#endif
    auto lctx = &(ctx->local)[BlockIdx];
    // setup blockid and coreid
    lctx->coreID = get_coreid();
    lctx->blockID = get_block_idx();
#if defined(__AIV__)
    lctx->subBlockID = get_subblockid();
#endif
    lctx->globalBlockID = BlockIdx;
    dcci(lctx, SINGLE_CACHE_LINE, CACHELINE_OUT);

    // reset register
    set_cond(0);

    SetStatus(lctx, STAGE_START);

    for (;;) {
        auto sts = GetStatus(lctx);
        if (sts == STAGE_AICPU_HS) {
            break;
        }
    }

    SetStatus(lctx, STAGE_READY);
    if ((ctx->profileFlags & MEGA_PROFILE_AICORE) != 0) {
        RunTaskLoop<true>(ctx, lctx);
    } else {
        RunTaskLoop<false>(ctx, lctx);
    }
#if __ENABLE_ASCENDC_PRINTF__
    asm __volatile__(
        "END\n"
        :);  // 仅在开启printf后用于强制退出,--cce-enable-print编译选项开启后如不强制退出会出现CCU PC地址异常等问题
#endif
}

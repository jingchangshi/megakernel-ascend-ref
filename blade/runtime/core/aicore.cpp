#include "kernel_operator.h"
#include "utils.h"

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
    if (m && m->taskCount < AICORE_MAX_EVENT_NUMS) {
        m->tasks[m->taskCount].opId = opId;
        m->tasks[m->taskCount].tileId = tileId;
        m->tasks[m->taskCount].execStart = t1;
        m->tasks[m->taskCount].execEnd = get_sys_cnt();
        m->taskCount++;
    }
}

inline [aicore] void FlushMetricStatistic(__gm__ struct Metrics *metrics)
{
    __gm__ volatile Metrics *m = (__gm__ volatile Metrics *)(metrics);
    if (m == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < m->taskCount; i++) {
        dcci(&m->tasks[i], SINGLE_CACHE_LINE, CACHELINE_OUT);
    }
    m->isMetricStop = 1;
    dcci(m, SINGLE_CACHE_LINE, CACHELINE_OUT);
}

inline [aicore] bool syncCounter(__gm__ struct CounterSyncInfo *info)
{
#ifdef ENABLE_PLATFORM_A5
    const int count = info->myCount;
    // GLM graphs overwhelmingly have a single counter dependency. Avoid the
    // pending bitmap setup and nested scan for this hot case.
    if (count == 1) {
        while (AscendC::ReadGmByPassDCache(
                   (__gm__ int32_t *)(info->myCounter[0])) != 0) {
        }
        return true;
    }
    bool pending[MY_COUNTER_MAX_NUM];
    for (int i = 0; i < count; i++) {
        pending[i] = true;
    }
    int pendingCount = count;

    int loopCnt = 0;
    while (pendingCount > 0) {
        for (int i = 0; i < count; i++) {
            if (pending[i]) {
                int32_t ret = AscendC::ReadGmByPassDCache(
                    (__gm__ int32_t *)(info->myCounter[i]));
                if (ret == 0) {
                    pending[i] = false;
                    pendingCount--;
                }
            }
        }
        loopCnt++;
    }
#else
    int curIdx = 0;
    int32_t ret;
    while (curIdx < info->myCount) {
        __asm__ __volatile__(""); //  防止编译器优化dcci
        dcci((__gm__ int32_t *)(info->myCounter[curIdx]), SINGLE_CACHE_LINE, CACHELINE_OUT);
        __asm__ __volatile__("");
        if ((ret = *(info->myCounter[curIdx])) == 0) {
            curIdx++;
        }
    }
#endif
    return true;
}

inline [aicore] void notifyDownstream(__gm__ struct CounterSyncInfo *info)
{
#ifdef ENABLE_PLATFORM_A5
    for (int i = 0; i < info->depCount; ++i) {
        atomicAdd((__gm__ int32_t *)info->depList[i], -1);
    }
#else
    set_atomic_none();
    set_atomic_add();
    set_atomic_s32();
    for (int i = 0; i < info->depCount; ++i) {
        st_atomic(-1, info->depList[i]);
        __asm__ __volatile__(""); //  防止编译器优化dcci
        dcci((__gm__ int32_t *)(info->depList[i]), SINGLE_CACHE_LINE, CACHELINE_OUT);
        __asm__ __volatile__("");
    }
    set_atomic_none();
#endif
}

using TritonFunc = void (*)(uint64_t, GM_ADDR, GM_ADDR, __gm__ int64_t *, int32_t, int32_t);
using AscendCFunc = void (*)(__gm__ uint8_t *, __gm__ uint8_t *, uint16_t, uint16_t);

extern "C" __global__[aicore] void KERNEL_ENTRY(pk_main)(int64_t ctxData)
{
    auto ctx = (__gm__ AicCtx *)ctxData;

#if defined(__AIV__) and defined(__MIX__)
    BlockIdx = get_block_idx() * get_subblockdim() + get_subblockid() + get_block_num();
#else
    BlockIdx = get_block_idx();
#endif
    auto lctx = &(ctx->local)[BlockIdx];
    bool profileAicore = (ctx->profileFlags & MEGA_PROFILE_AICORE) != 0;
    auto metrics = profileAicore ? &(ctx->profSts)[BlockIdx] : nullptr;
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
    uint64_t lastCond = 0, curCond = 0, idx, lastIdx;
    // ringIdx 专门用于 ring queue 读取索引，与 lastCond 解耦：
    // lastCond 仅作为 set_cond 参数通知 CPU 侧 checkComplete；
    // 预通知模式下每个 tile 有 2 次 setCond（预通知 + 真完成），
    // 若复用 lastCond 索引 ring 会导致读位置越界/错位。
    uint64_t ringIdx = 0;
    uint32_t lastDMB = 0, preloadFlag = 0;

    __gm__ struct CounterSyncInfo *localSyncInfo = nullptr;

    TaskEle ele;
    TaskEle lastEle;
    SetStatus(lctx, STAGE_START_LOOP);
    uint64_t dataMainBaseVal = 0;
    do {
        __asm__ volatile("MOV %0, DATA_MAIN_BASE\n" : "+l"(dataMainBaseVal));
    } while (dataMainBaseVal == 0);

    AscendC::SetSyncBaseAddr(ctx->fftsAddr);
    set_atomic_none();
    while (true) {
#ifdef LOAD_BALANCE
        if (ringIdx == lastDMB) {
            __asm__ volatile("MOV %0, DATA_MAIN_BASE\n" : "+l"(dataMainBaseVal));
            lastDMB = (uint32_t)dataMainBaseVal;
            continue;
        }
        idx = ringIdx % TASK_RING_SIZE;
        ringIdx++;
#else
        if (lastCond == lastDMB) {
            __asm__ volatile("MOV %0, DATA_MAIN_BASE\n" : "+l"(dataMainBaseVal));
            lastDMB = (uint32_t)dataMainBaseVal;
            continue;
        }
        idx = lastCond % TASK_RING_SIZE;
#endif
        dcci((__gm__ void *)&lctx->ring[idx], SINGLE_CACHE_LINE, CACHELINE_OUT);
        __gm__ TaskEle *ringEle = &lctx->ring[idx];
        ele.opId = ringEle->opId;
        ele.tileId = ringEle->tileId;
        ele.tileCnt = ringEle->tileCnt;
        ele.data = ringEle->data;
        ele.scoreboradPtr = ringEle->scoreboradPtr;
        ele.dependInfo = ringEle->dependInfo;
        if (ele.opId == QUIT_OPCODE) {
            break;
        }

        // Op metadata is immutable for the lifetime of a launch. Fetch it
        // before waiting on pre-dispatch dependencies so the GM reads can be
        // hidden by the producer wait instead of extending the launch slope.
        __gm__ OpCtx *oc = &ctx->opCtx[ele.opId];
        void *opAddr = oc->addr;
        int64_t mixAivOffset = oc->mix_aiv_offset;
        uint32_t argsOffset = oc->args_offset;
        uint32_t tilingOffset = oc->tiling_offset;
        MK_KernelType kernelType = oc->kernel_type;

        uint32_t oldFlag = preloadFlag;
        while (ele.scoreboradPtr != nullptr && oldFlag == preloadFlag) {
            __asm__ volatile("MOV %0, DATA_MAIN_BASE\n" : "+l"(dataMainBaseVal));
            preloadFlag = (uint32_t)(dataMainBaseVal >> 32);
        }

// 预下发poll: 轮询前向依赖算子是否满足
#if defined(ENABLE_PRE_DISPATCH)
        // 计数器同步: 自旋等自己的计数器归零
        __gm__ struct CounterSyncInfo *localSyncInfo = (__gm__ struct CounterSyncInfo *)ele.dependInfo;
        if (localSyncInfo != nullptr && localSyncInfo->skipPreDispatch == 0  && localSyncInfo->myCount > 0) {
            uint64_t t0 = profileAicore ? get_sys_cnt() : 0;
            bool isReady = syncCounter(localSyncInfo);
            if (profileAicore && isReady) {
                AddMetricStatistic(metrics, ele.opId, 8888, t0);
            }
        }
        // 提前通知 AI CPU 做下一批调度
        if (localSyncInfo != nullptr && localSyncInfo->nextTileSkipPreDispatch == 0) {
            set_cond(++lastCond);
        }
#endif
        uint64_t t1 = profileAicore ? get_sys_cnt() : 0;
        uint16_t tileId = ele.tileId;
        uint16_t tileCnt = ele.tileCnt;
        __gm__ int64_t *args_ptr =
            reinterpret_cast<__gm__ int64_t *>(reinterpret_cast<__gm__ uint8_t *>(ctx) + argsOffset);
        int32_t tileid = tileId;
        int32_t tilecnt = tileCnt;
#if defined(__AIV__)
        uintptr_t func = (uintptr_t)opAddr + mixAivOffset;
#else
        uintptr_t func = (uintptr_t)opAddr;
#endif
#if __ENABLE_ASCENDC_PRINTF__
        AscendC::printf("enter aicore oc->addr=%p oc->mix_aiv_offset %p func=%p \n", opAddr, mixAivOffset, func);
#endif
        __gm__ uint8_t* ios = (__gm__ uint8_t*)ctx + argsOffset;
        __gm__ uint8_t* args = (__gm__ uint8_t*)ctx + tilingOffset;
        if (static_cast<uint32_t>(kernelType) & TRITON_FLAG) {
            TritonFunc tritonFunc = reinterpret_cast<TritonFunc>(func);
            GM_ADDR usrWorkspace = (GM_ADDR)(ctx->workspace);
            tritonFunc(ctx->fftsAddr, (GM_ADDR)0, (GM_ADDR)usrWorkspace, args_ptr, tileid, tilecnt);
            pipe_barrier(PIPE_ALL);
        } else {
            AscendCFunc ascendCFunc = reinterpret_cast<AscendCFunc>(func);
            if (ele.data != nullptr) {
                // mq op long running mode
                args = (__gm__ uint8_t *)ele.data;
                ascendCFunc(ios, args, tileId, tileCnt);
            } else {
                ascendCFunc(ios, args, tileId, tileCnt);
            }
        }
        if (profileAicore) {
            AddMetricStatistic(metrics, ele.opId, ele.tileId, t1);
        }
// 预下发notify: 消减后向算子依赖数量
#if defined(ENABLE_PRE_DISPATCH)
#ifdef LOAD_BALANCE
        set_cond(++lastCond);
#else
        if (localSyncInfo == nullptr || (localSyncInfo != nullptr && localSyncInfo->nextTileSkipPreDispatch == 1)) {
            set_cond(++lastCond);
        }
#endif
        // 通知: 对下游 tile 的计数器做 atomic_sub
        if (localSyncInfo != nullptr && localSyncInfo->depCount > 0) {
            uint64_t t2 = profileAicore ? get_sys_cnt() : 0;
            notifyDownstream(localSyncInfo);
            if (profileAicore) {
                AddMetricStatistic(metrics, ele.opId, 9999, t2);
            }
        }
#else
        set_cond(++lastCond);
#endif
    }

    lctx->_lastInfo = (uint64_t)ctx->opCtx[0].addr;
    dcci(&lctx->_lastInfo, SINGLE_CACHE_LINE, CACHELINE_OUT);
    if (profileAicore) {
        FlushMetricStatistic(metrics);
    }
    SetStatus(lctx, STAGE_QUIT);

    while (true) {
        auto sts = GetStatus(lctx);
        if (sts == STAGE_QUIT_ACK) {
            break;
        }
    }
#if __ENABLE_ASCENDC_PRINTF__
    asm __volatile__(
        "END\n"
        :);  // 仅在开启printf后用于强制退出,--cce-enable-print编译选项开启后如不强制退出会出现CCU PC地址异常等问题
#endif
}

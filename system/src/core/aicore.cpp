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

inline [aicore] void SetStatus(__gm__ AicLocal *lctx, uint32_t val){
#ifdef __AIV__
    lctx->dfxSts = val | DFX_AIV_FLAG;
#else
    lctx->dfxSts = val | DFX_AIC_FLAG;
#endif
    dcci(&lctx->dfxSts, SINGLE_CACHE_LINE, CACHELINE_OUT);
    __asm__ __volatile__("");//barrier
}
inline [aicore] uint32_t GetStatus(__gm__ AicLocal *lctx){
    dcci(&lctx->dfxSts, SINGLE_CACHE_LINE, CACHELINE_OUT);
    return lctx->dfxSts;
}
/*
inline [aicore] void PipeSync() {
#if defined(__AIV__)
    //set_flag(PIPE_ALL, PIPE_ALL, EVENT_ID7);
    //wait_flag(PIPE_ALL, PIPE_ALL, EVENT_ID7);
    //pipe_barrier(PIPE_S);
    //pipe_barrier(PIPE_V);
    //pipe_barrier(PIPE_M);
    //pipe_barrier(PIPE_MTE1);
    //pipe_barrier(PIPE_MTE2);
    //pipe_barrier(PIPE_MTE3);
    pipe_barrier(PIPE_ALL);
    //pipe_barrier(PIPE_MTE4);
    //pipe_barrier(PIPE_MTE5);
    //pipe_barrier(PIPE_V2);
    //pipe_barrier(PIPE_FIX);
    //set_flag(PIPE_S, PIPE_V, EVENT_ID7);
    //wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
#else
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
#endif
}*/

inline [aicore]  void AddMetricStatistic(__gm__ struct Metrics *m, uint16_t opId, uint16_t tileId, int64_t t1)
{
    if (m && m->taskCount < AICORE_MAX_EVENT_NUMS) {
        m->tasks[m->taskCount].opId = opId;
        m->tasks[m->taskCount].tileId = tileId;
        m->tasks[m->taskCount].execStart = t1;
        m->tasks[m->taskCount].execEnd = get_sys_cnt();
        m->taskCount++;
    }
}

inline [aicore]  void FlushMetricStatistic(__gm__ struct Metrics *metrics)
{
    __gm__ volatile Metrics* m = (__gm__ volatile Metrics*)(metrics);
    if (m == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < m->taskCount; i++) {
        dcci(&m->tasks[i], SINGLE_CACHE_LINE, CACHELINE_OUT);
    }
    m->isMetricStop = 1;
    dcci(m, SINGLE_CACHE_LINE, CACHELINE_OUT);
}

typedef void (*TritonFunc)(uint64_t, GM_ADDR, GM_ADDR,  __gm__ int64_t*, int32_t, int32_t);
typedef void (*AscendCFunc)(__gm__ uint8_t*, __gm__ uint8_t*, uint16_t, uint16_t);

//#define ENABLE_PROFILE_AICORE
extern "C" __global__ [aicore] void KERNEL_ENTRY(pk_main)(int64_t ctxData) {
    auto ctx = (__gm__ AicCtx *) ctxData;

#if defined(__AIV__) and defined(__MIX__)
    BlockIdx = get_block_idx() * get_subblockdim() + get_subblockid() + get_block_num();
#else
    BlockIdx = get_block_idx();
#endif
    auto lctx = &(ctx->local)[BlockIdx];
#if defined(ENABLE_PROFILE) && defined(ENABLE_PROFILE_AICORE)
    auto metrics = &(ctx->profSts)[BlockIdx];
#endif
    //setup blockid and coreid
    lctx->coreID = get_coreid();
    lctx->blockID = get_block_idx();
#if defined(__AIV__)
    lctx->subBlockID = get_subblockid();
#endif
    lctx->globalBlockID = BlockIdx;
    dcci(lctx, SINGLE_CACHE_LINE, CACHELINE_OUT);

    //reset register
    set_cond(0);

    SetStatus(lctx, STAGE_START);

    for(;;){
        auto sts = GetStatus(lctx);
        if(sts == STAGE_AICPU_HS)break;
    }

    SetStatus(lctx, STAGE_READY);
    uint64_t lastCond = 0, idx;
    uint32_t lastDMB = 0, preloadFlag = 0;
    TaskEle ele;

    SetStatus(lctx, STAGE_START_LOOP);
    uint64_t dataMainBaseVal = 0;
    do {
        __asm__ volatile("MOV %0, DATA_MAIN_BASE\n" : "+l"(dataMainBaseVal));
    } while (dataMainBaseVal == 0);

    AscendC::SetSyncBaseAddr(ctx->fftsAddr);
    while(true)
    {
        if(lastCond == lastDMB){
            //lastDMB = get_data_main_base();
            __asm__ volatile("MOV %0, DATA_MAIN_BASE\n" : "+l"(dataMainBaseVal));
            lastDMB = (uint32_t)dataMainBaseVal;
            // preloadFlag = (uint32_t)(dataMainBaseVal >> 32);
            continue;
        }
        idx = lastCond % TASK_RING_SIZE;
        dcci((__gm__ void *)&lctx->ring[idx], SINGLE_CACHE_LINE, CACHELINE_OUT);
        ele.opId = lctx->ring[idx].opId;
        ele.tileId = lctx->ring[idx].tileId;
        ele.tileCnt = lctx->ring[idx].tileCnt;
        ele.data = lctx->ring[idx].data;
        ele.scoreboradPtr = lctx->ring[idx].scoreboradPtr;
        if(ele.opId == QUIT_OPCODE)
            break;

        // uint64_t preTime = get_sys_cnt();
        uint32_t oldFlag = preloadFlag;
        while (ele.scoreboradPtr != nullptr && oldFlag == preloadFlag) {
            __asm__ volatile("MOV %0, DATA_MAIN_BASE\n" : "+l"(dataMainBaseVal));
            preloadFlag = (uint32_t)(dataMainBaseVal >> 32);
//             if (get_sys_cnt() - preTime > 50 * 3000) {
// #if defined(ENABLE_PROFILE) && defined(ENABLE_PROFILE_AICORE)
//                 AddMetricStatistic(metrics, ele.opId, ele.tileId, preTime);
// #endif
//                 break;
//             }
        }

#if defined(ENABLE_PROFILE) && defined(ENABLE_PROFILE_AICORE)
        uint64_t t1 = get_sys_cnt();
#endif
        __gm__ OpCtx *oc = &ctx->opCtx[ele.opId];
        uint16_t tileId = ele.tileId;
        uint16_t tileCnt = ele.tileCnt;
        __gm__ int64_t *args_ptr =
            reinterpret_cast<__gm__ int64_t *>(reinterpret_cast<__gm__ uint8_t *>(ctx) + oc->args_offset);
        int32_t tileid = tileId;
        int32_t tilecnt = tileCnt;
#if defined(__AIV__)
        uintptr_t func = (uintptr_t)oc->addr + oc->mix_aiv_offset;
#else
        uintptr_t func = (uintptr_t)oc->addr;
#endif
        __gm__ uint8_t* ios = (__gm__ uint8_t*)ctx + oc->args_offset;
        __gm__ uint8_t* args = (__gm__ uint8_t*)ctx + oc->args_offset + sizeof(void*) * ctx->ioCapacity;
        if (oc->type & TRITON_FLAG) {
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
#if defined(ENABLE_PROFILE) && defined(ENABLE_PROFILE_AICORE)
        AddMetricStatistic(metrics, ele.opId, ele.tileId, t1);
#endif
        set_cond(++lastCond);
    }
    //lctx->_lastInfo = lastDMB;
    lctx->_lastInfo = (uint64_t)ctx->opCtx[0].addr;
    dcci(&lctx->_lastInfo, SINGLE_CACHE_LINE, CACHELINE_OUT);
#if defined(ENABLE_PROFILE) && defined(ENABLE_PROFILE_AICORE)
    FlushMetricStatistic(metrics);
#endif
    SetStatus(lctx, STAGE_QUIT);

    for(;;){
        auto sts = GetStatus(lctx);
        if(sts == STAGE_QUIT_ACK)break;
    }
#if KERNEL_PRINTF_ENABLE
    asm __volatile__("END\n":); // 仅在开启printf后用于强制退出,--cce-enable-print编译选项开启后如不强制退出会出现CCU PC地址异常等问题
#endif
}

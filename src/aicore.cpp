#include "kernel_operator.h"
#include "utils.h"

#ifdef __AIV__
#define KERNEL_ENTRY(x) x##_0_mix_aiv
#else
#define KERNEL_ENTRY(x) x##_0_mix_aic
#endif

#if defined(__MIX__) && defined(__AIV__)
#define blockIdx __v_blockIdx
#endif
[[block_local]] int blockIdx;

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

extern "C" __global__ [aicore] void KERNEL_ENTRY(pk_main)(int64_t ctxData) {
    auto ctx = (__gm__ AicCtx *) ctxData;

#if defined(__AIV__) and defined(__MIX__)
    blockIdx = get_block_idx() * get_subblockdim() + get_subblockid() + get_block_num();
#else
    blockIdx = get_block_idx();
#endif
    auto lctx = &(ctx->local)[blockIdx];
    //setup blockid and coreid
    lctx->coreID = get_coreid();
    lctx->blockID = get_block_idx();
#if defined(__AIV__)
    lctx->subBlockID = get_subblockid();
#endif
    lctx->globalBlockID = blockIdx;
    dcci(lctx, SINGLE_CACHE_LINE, CACHELINE_OUT);

    //reset register
    set_cond(0);

    SetStatus(lctx, STAGE_START);

    for(;;){
        auto sts = GetStatus(lctx);
        if(sts == STAGE_AICPU_HS)break;
    }

    SetStatus(lctx, STAGE_READY);
    //for loop
    uint64_t lastCond = 0, lastDMB = 0, idx;
    // void (*func)(void) = NULL;
    typedef void (*func_t)(__gm__ uint8_t*, uint16_t, uint16_t);
//    typedef void (*func_t)();
    func_t func = NULL;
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
            __asm__ volatile("MOV %0, DATA_MAIN_BASE\n" : "+l"(lastDMB));
            continue;
        }
        idx = lastCond % TASK_RING_SIZE;
        dcci((__gm__ void *)&lctx->ring[idx], SINGLE_CACHE_LINE, CACHELINE_OUT);
        // ele.val = lctx->ring[idx].val;
        ele.opId = lctx->ring[idx].opId;
        ele.tileId = lctx->ring[idx].tileId;
        ele.tileCnt = lctx->ring[idx].tileCnt;
        ele.data = lctx->ring[idx].data;
        if(ele.opId == QUIT_OPCODE)
            break;

        __gm__ OpCtx *oc = &ctx->opCtx[ele.opId];
        // 暂时这样，其实是tile的i坐标
        uint16_t i = ele.tileId;
        // 暂时这样，其实是tile的j坐标
        uint16_t j = ele.tileCnt;
#if defined(__AIV__)
        func = (func_t)((uintptr_t)oc->addr + oc->mix_aiv_offset);
#else
        func = (func_t)((uintptr_t)oc->addr);
#endif
        __gm__ uint8_t* args_ptr = (__gm__ uint8_t*)ctx + oc->args_offset;
        // func(args_ptr, i, j);
        if (ele.data != nullptr) {
            // mq op long running mode
            args_ptr = (__gm__ uint8_t *)ele.data;
            func(args_ptr, i, j);
        } else {
            func(args_ptr, i, j);
        }
        set_cond(++lastCond);
    }
    //lctx->_lastInfo = lastDMB;
    lctx->_lastInfo = (uint64_t)ctx->opCtx[0].addr;
    dcci(&lctx->_lastInfo, SINGLE_CACHE_LINE, CACHELINE_OUT);
    SetStatus(lctx, STAGE_QUIT);
}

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

///////////////////////////////////////////////////////////////////////
// score board format
// tile 0 flag (128Byte) | tile 1 flag(128Byte) | ......| tile tileCnt-1 flag(128Byte)
///////////////////////////////////////////////////////////////////////
inline [aicore] void updateDep(__gm__ uint8_t *score_board, int tile_index)
{
    // set flag 1
    if (score_board == nullptr) {
        // AscendC::printf("score_board is null\n");
        return;
    }
    score_board[tile_index * 64] = 1;
    dcci(&(score_board[tile_index * 64]), SINGLE_CACHE_LINE);
}

inline [aicore] bool compare(__gm__ uint8_t *score_board, int last_op_tile_cnt)
{
    // AscendC::DataCopyPad<datatype>(yGm, yLocal, copyParams);
    for (int i = 0; i < last_op_tile_cnt; ++i) {
        dcci(&(score_board[i * 64]), SINGLE_CACHE_LINE);

        if (score_board[i * 64] != 1) {
            return false;
        }
    }

    return true;
}

inline [aicore] void SynchronizeDep(__gm__ uint8_t* dependInfoIn, uint16_t opId)
{
    if (dependInfoIn == nullptr) {
        return;
    }
    
    __gm__ struct DependInfo *dependInfo = (__gm__ struct DependInfo *)dependInfoIn;
    // check all flags
    bool allFlagOk = false;
    while (true) {
        // mte to ub last_op_tile_cnt
        for (int i = 0; i < dependInfo->scoreboardSynCount; ++i) {
            allFlagOk = compare(dependInfo->scoreboardDepSynList[i], dependInfo->scoreboardDepTileCount[i]);
            if (!allFlagOk) {
                break;
            }
        }

        if (allFlagOk) {
            break;
        }
    }
}

typedef void (*TritonFunc)(uint64_t, GM_ADDR, GM_ADDR,  __gm__ int64_t*, int32_t, int32_t);
// typedef void (*AscendCFunc)(__gm__ uint8_t*&, __gm__ uint8_t*, uint16_t, uint16_t);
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

    for(;;) {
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
        ele.dependInfo = lctx->ring[idx].dependInfo;

        if(ele.opId == QUIT_OPCODE)
            break;

        uint32_t oldFlag = preloadFlag;
        while (ele.scoreboradPtr != nullptr && oldFlag == preloadFlag) {
            __asm__ volatile("MOV %0, DATA_MAIN_BASE\n" : "+l"(dataMainBaseVal));
            preloadFlag = (uint32_t)(dataMainBaseVal >> 32);
        }

        // 位置待调整
        if (ele.opId != 0 && ele.dependInfo != nullptr && ele.dependInfo->opIsNotFineGrainedOp) { // 第一个算子的tile没有依赖，不需要执行dep
            SynchronizeDep((__gm__ uint8_t *)ele.dependInfo, ele.opId);
        }
        
        if (ele.dependInfo != nullptr && ele.dependInfo->nextOpIsNotFineGrainedOp) {
            set_cond(++lastCond); // 下一个算子是粗粒度依赖，cb可提前执行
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
        __gm__ uint8_t* args = (__gm__ uint8_t*)ctx + oc->tiling_offset;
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
        if (ele.dependInfo != nullptr && ele.dependInfo->nextOpIsNotFineGrainedOp) { // 下一个op是粗粒度依赖，因此需要更新scoreboard_next
            updateDep((__gm__ uint8_t *)ele.dependInfo->scoreboardUpdate, tileId); // 更新下一个op的scoreBoard的i位置
        }

        if (ele.dependInfo != nullptr && (!ele.dependInfo->nextOpIsNotFineGrainedOp)) {
            set_cond(++lastCond); // 下一个算子是非粗粒度依赖，cb调用不变
        }
    }

    lctx->_lastInfo = (uint64_t)ctx->opCtx[0].addr;
    dcci(&lctx->_lastInfo, SINGLE_CACHE_LINE, CACHELINE_OUT);
#if defined(ENABLE_PROFILE) && defined(ENABLE_PROFILE_AICORE)
    FlushMetricStatistic(metrics);
#endif
    SetStatus(lctx, STAGE_QUIT);

    while (true) {
        auto sts = GetStatus(lctx);
        if (sts == STAGE_QUIT_ACK) {
            break;
        }
    }
#if __ENABLE_ASCENDC_PRINTF__
    asm __volatile__("END\n":); // 仅在开启printf后用于强制退出,--cce-enable-print编译选项开启后如不强制退出会出现CCU PC地址异常等问题
#endif
}

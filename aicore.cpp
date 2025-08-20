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
}

extern "C" __global__ [aicore] void KERNEL_ENTRY(pk_main)(int64_t ctxData){
    auto ctx = (__gm__ AicCtx *)ctxData;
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
    set_cond(-1);
    SetStatus(lctx, STAGE_START);

}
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
    lctx->dfsSts = val;
    dcci(&lctx->dfsSts, SINGLE_CACHE_LINE, CACHELINE_OUT);
}

extern "C" __global__ [aicore] void KERNEL_ENTRY(pk_main)(int64_t ctxData){
    auto ctx = (__gm__ AicCtx *)ctxData;
#if defined(__AIV__) and defined(__MIX__)
    blockIdx = get_block_idx() * get_subblockdim() + get_subblockid() + get_block_num();
    auto lctx = &(ctx->local)[get_block_idx() + blockIdx];
#else
    blockIdx = get_block_idx();
    auto lctx = &(ctx->local)[blockIdx];
#endif
    SetStatus(lctx, STAGE_START);
}
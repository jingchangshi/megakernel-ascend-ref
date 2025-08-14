#include "utils.h"

#ifdef __AIV__
#define KERNEL_ENTRY(x) x##_0_mix_aiv
#else
#define KERNEL_ENTRY(x) x##_0_mix_aic
#endif

extern "C" __global__ [aicore] void KERNEL_ENTRY(pk_main)(int64_t ctxData){
    auto *ctx = (AicCtx *)ctxData;
    int blockIdx = get_block_idx();
}
#include "kernel_operator.h"
#include "shmem.h"
#include "../op_host/allreduce_tiling.h"
#include "allreduce.h"
extern "C" __attribute__((noinline)) __aicore__ void allreduce_kernel_impl(__gm__ uint8_t *ios, __gm__ uint8_t *args, uint16_t tileI, uint16_t tileCnt)
{
    return;
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t *)ios;
    GM_ADDR inData = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR outData = (GM_ADDR)(ios_ptr[1]);

    __gm__ AllReduceTilingData *tiling_ptr = (__gm__ AllReduceTilingData *)args;
    uint32_t len = tiling_ptr->len;
    uint32_t rank = tiling_ptr->rank;
    uint32_t rankSize = tiling_ptr->rankSize;
    all_reduce_shmem<bfloat16_t>(inData, outData, inData, len, rank, rankSize, tileI);
}

extern "C" __global__ __aicore__ void allreduce_kernel(){
    allreduce_kernel_impl(nullptr, nullptr, 0, 0);
}

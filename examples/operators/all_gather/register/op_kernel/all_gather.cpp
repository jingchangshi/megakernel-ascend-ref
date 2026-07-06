#include "kernel_operator.h"
#include "shmem.h"
#include "../op_host/allgather_tiling.h"
#include "allgather.h"

inline __aicore__ void all_gather_identity(GM_ADDR inData, GM_ADDR outData, uint32_t len)
{
    AscendC::GlobalTensor<uint8_t> src;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(inData));
    AscendC::GlobalTensor<uint8_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(outData));
    ag_CopyGMToGM(dst, src, len, len);
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" __attribute__((noinline)) __aicore__ void all_gather_kernel_impl(__gm__ uint8_t *ios, __gm__ uint8_t *args, uint16_t tileI, uint16_t tileCnt)
{
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t *)ios;
    GM_ADDR inData = (GM_ADDR)(ios_ptr[0]);
    // ios: [x, allgather_ranks, y] — output is at index 2
    GM_ADDR outData = (GM_ADDR)(ios_ptr[2]);

    __gm__ AllGatherTilingData *tiling_ptr = (__gm__ AllGatherTilingData *)args;
    uint32_t len = tiling_ptr->len;
    uint32_t rank = tiling_ptr->rank;
    uint32_t rankSize = tiling_ptr->rankSize;
    uint32_t useShmem = tiling_ptr->useShmem;
    uint32_t numTokens = tiling_ptr->numTokens;

    if (useShmem) {
        if (tileI >= rankSize) {
            return;
        }
        all_gather_shmem(inData, outData, inData, len, rank, rankSize, tileI, numTokens);
    } else {
        all_gather_identity(inData, outData, len);
    }
}

extern "C" __global__ __aicore__ void all_gather_kernel(){
    all_gather_kernel_impl(nullptr, nullptr, 0, 0);
}

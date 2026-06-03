#include "kernel_operator.h"
#include "shmem.h"
#include "../op_host/allreduce_tiling.h"
#include "allreduce.h"

inline __aicore__ void all_reduce_identity(GM_ADDR inData, GM_ADDR outData, uint32_t len)
{
    AscendC::GlobalTensor<bfloat16_t> src;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inData));
    AscendC::GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(outData));
    CopyGMToGM<bfloat16_t>(dst, src, len, len);
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" __attribute__((noinline)) __aicore__ void allreduce_kernel_impl(__gm__ uint8_t *ios, __gm__ uint8_t *args, uint16_t tileI, uint16_t tileCnt)
{
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t *)ios;
    GM_ADDR inData = (GM_ADDR)(ios_ptr[0]);
    GM_ADDR outData = (GM_ADDR)(ios_ptr[1]);

    __gm__ AllReduceTilingData *tiling_ptr = (__gm__ AllReduceTilingData *)args;
    uint32_t len = tiling_ptr->len;
    uint32_t rank = tiling_ptr->rank;
    uint32_t rankSize = tiling_ptr->rankSize;
    uint32_t useShmem = tiling_ptr->useShmem;

    // AscendC::printf("[allreduce]len:%d\n", len);
    // AscendC::printf("[allreduce]rank:%d\n", rank);
    // AscendC::printf("[allreduce]rankSize:%d\n", rankSize);
    // AscendC::printf("[allreduce]useShmem:%d\n", useShmem);
    // AscendC::printf("[allreduce]inData:%llx\n", inData);
    // AscendC::printf("[allreduce]outData:%llx\n", outData);

    if (useShmem) {
        if (tileI >= rankSize) {
            return;
        }
        all_reduce_shmem<bfloat16_t>(inData, outData, inData, len, rank, rankSize, tileI);
    } else {
        all_reduce_identity(inData, outData, len);
    }
}

extern "C" __global__ __aicore__ void allreduce_kernel(){
    allreduce_kernel_impl(nullptr, nullptr, 0, 0);
}

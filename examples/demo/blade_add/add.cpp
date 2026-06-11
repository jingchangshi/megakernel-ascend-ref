#include <vector>
#include <cstdint>
#include <cstdio>

#include "acl/acl.h"
#include "kernel_operator.h"

extern "C" __attribute__((noinline)) __aicore__ void tiled_add_impl(__gm__ uint8_t *ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt)
{
    if (tId >= tCnt) {
        return ;
    }
    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;

    __gm__ float *x = (__gm__ float*)(ios_ptr[0]);
    __gm__ float *y = (__gm__ float*)(ios_ptr[1]);
    __gm__ float *z = (__gm__ float*)(ios_ptr[2]);

    unsigned int blockLength = (unsigned int)(args_ptr[0]);

    // for (int i = 0; i < blockLength; i++) {
    //     z[tId * blockLength + i] = x[tId * blockLength + i] + y[tId * blockLength + i];
    // }

    AscendC::GlobalTensor<float> xGm, yGm, zGm;
    xGm.SetGlobalBuffer(x + tId * blockLength, blockLength);
    yGm.SetGlobalBuffer(y + tId * blockLength, blockLength);
    zGm.SetGlobalBuffer(z + tId * blockLength, blockLength);

    AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAllocator;
    AscendC::LocalTensor<float> xLocal = ubAllocator.Alloc<AscendC::TPosition::VECIN, float>(blockLength);
    AscendC::LocalTensor<float> yLocal = ubAllocator.Alloc<AscendC::TPosition::VECIN, float>(blockLength);

    AscendC::LocalTensor<float> zLocal = ubAllocator.Alloc<AscendC::TPosition::VECOUT, float>(blockLength);

    AscendC::DataCopy(xLocal, xGm, blockLength);
    AscendC::DataCopy(yLocal, yGm, blockLength);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::Add(zLocal, xLocal, yLocal, blockLength);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::DataCopy(zGm, zLocal, blockLength);
    AscendC::PipeBarrier<PIPE_ALL>();
}


extern "C" __global__ __aicore__ void tiled_add()
{
    tiled_add_impl(nullptr, nullptr, 0, 0);
}
#include "kernel_operator.h"
#include "../op_host/slice_tiling.h"

using namespace AscendC;
using namespace mk::operators;

template <typename T>
class KernelSlice {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR offsets, GM_ADDR size, GM_ADDR y,
        __gm__ uint8_t* args,
        uint16_t tId, uint16_t tCnt)
    {
        const __gm__ uint32_t* tiling_u32 = reinterpret_cast<const __gm__ uint32_t*>(args);
        totalRows  = tiling_u32[0];
        xColStride = tiling_u32[1];
        blockRows  = tiling_u32[2];

        rowStart = tId * blockRows;
        if (rowStart >= totalRows) {
            rowWork = 0;
            return;
        }
        rowWork = (rowStart + blockRows > totalRows) ? (totalRows - rowStart) : blockRows;

        // 从 offsets 和 size 读取切片参数
        // offsets = [row_offset, col_offset]
        // size    = [row_size, col_size]
        __gm__ int64_t* offsets_gm = reinterpret_cast<__gm__ int64_t*>(offsets);
        __gm__ int64_t* size_gm    = reinterpret_cast<__gm__ int64_t*>(size);

        sliceStartCol = (offsets_gm != nullptr) ? static_cast<uint32_t>(offsets_gm[1]) : 0;
        sliceColWidth = (size_gm != nullptr)    ? static_cast<uint32_t>(size_gm[1])    : xColStride;

        ubFactor = 2048;

        xGm.SetGlobalBuffer(
            (__gm__ T*)x + rowStart * xColStride + sliceStartCol,
            rowWork * xColStride);

        yGm.SetGlobalBuffer(
            (__gm__ T*)y + rowStart * sliceColWidth,
            rowWork * sliceColWidth);

        uint32_t alignedBytes = (ubFactor * sizeof(T) + 31) / 32 * 32;
        pipe.InitBuffer(inQueueX, 2, alignedBytes);
    }

    __aicore__ inline void Process()
    {
        if (rowWork == 0) {
            PipeBarrier<PIPE_ALL>();
            return;
        }

        for (uint32_t r = 0; r < rowWork; r++) {
            uint32_t j_max = (sliceColWidth + ubFactor - 1) / ubFactor;

            for (uint32_t j = 0; j < j_max; j++) {
                uint32_t currChunk = (j + 1 == j_max)
                    ? (sliceColWidth - j * ubFactor)
                    : ubFactor;

                uint32_t xGmOffset = r * xColStride + j * ubFactor;
                uint32_t yGmOffset = r * sliceColWidth + j * ubFactor;

                LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();

                DataCopy(xLocal, xGm[xGmOffset], currChunk);
                PipeBarrier<PIPE_ALL>();
                DataCopy(yGm[yGmOffset], xLocal, currChunk);

                inQueueX.FreeTensor(xLocal);
                PipeBarrier<PIPE_MTE3>();
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueueX;

    GlobalTensor<T> xGm, yGm;
    uint32_t totalRows, xColStride, sliceStartCol, sliceColWidth;
    uint32_t blockRows, rowWork, rowStart;
    uint32_t ubFactor;
};

extern "C" __attribute__((noinline)) __aicore__ void slice_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x       = (GM_ADDR)(args_ptr[0]);
    GM_ADDR offsets = (GM_ADDR)(args_ptr[1]);
    GM_ADDR size    = (GM_ADDR)(args_ptr[2]);
    GM_ADDR y       = (GM_ADDR)(args_ptr[3]);

    KernelSlice<bfloat16_t> op;
    op.Init(x, offsets, size, y, args, tId, tCnt);
    op.Process();
}

extern "C" __global__ __aicore__ void slice()
{
    slice_impl(nullptr, nullptr, 0, 0);
}
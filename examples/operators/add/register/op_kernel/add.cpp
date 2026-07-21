#include "kernel_operator.h"
#include "../op_host/add_tiling.h"

using namespace AscendC;

template <typename T>
class KernelAdd {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                const __gm__ AddOpTilingData* tiling,
                                uint16_t tId, uint16_t tCnt)
    {
        numRow = tiling->numRow;
        numCol = tiling->numCol;
        blockRows = tiling->blockRows;
        x2Broadcast = tiling->x2Broadcast;  // 0=普通, 1=[1,N]广播, 2=[N]一维广播

        rowStart = tId * blockRows;

        if (rowStart >= numRow) {
            rowWork = 0;
            return;
        } else {
            rowWork = (rowStart + blockRows > numRow) ? (numRow - rowStart) : blockRows;
        }

        ubFactor = numCol;

        x1Gm.SetGlobalBuffer((__gm__ T*)x1 + rowStart * numCol, rowWork * numCol);
        yGm.SetGlobalBuffer((__gm__ T*)y + rowStart * numCol, rowWork * numCol);
        
        if (x2Broadcast == 0) {
            // 普通模式: x2 是 [M, N]
            x2Gm.SetGlobalBuffer((__gm__ T*)x2 + rowStart * numCol, rowWork * numCol);
        } else {
            // 广播模式: x2 是 [1, N] 或 [N]，只读一行或一维
            x2Gm.SetGlobalBuffer((__gm__ T*)x2, numCol);
        }

        // 自动按32字节向上对齐
        uint32_t alignedBytes = (ubFactor * sizeof(T) + 31) / 32 * 32;

        pipe.InitBuffer(inQueueX1, 1, alignedBytes);
        pipe.InitBuffer(inQueueX2, 1, alignedBytes);
        pipe.InitBuffer(outQueueY, 1, alignedBytes);
    }

    __aicore__ inline void Process()
    {
        if (rowWork == 0) {
            PipeBarrier<PIPE_ALL>();
            return;
        }

        for (uint32_t r = 0; r < rowWork; r++) {
            
            uint32_t currChunkElements = numCol;
            uint32_t gmOffset = r * numCol;

            LocalTensor<T> x1Local = inQueueX1.AllocTensor<T>();
            LocalTensor<T> x2Local = inQueueX2.AllocTensor<T>();
            LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();

            // 搬入 x1 数据
            DataCopy(x1Local, x1Gm[gmOffset], currChunkElements);
            
            // 搬入 x2 数据（根据广播模式）
            if (x2Broadcast == 0) {
                // 普通模式: 从 x2 的对应行读取
                DataCopy(x2Local, x2Gm[gmOffset], currChunkElements);
            } else {
                // 广播模式: [1, N] 或 [N]，每次都从第 0 行读取
                DataCopy(x2Local, x2Gm, currChunkElements);
            }

            PipeBarrier<PIPE_ALL>();
            Add(yLocal, x1Local, x2Local, currChunkElements);
            PipeBarrier<PIPE_ALL>();

            DataCopy(yGm[gmOffset], yLocal, currChunkElements);
            
            inQueueX1.FreeTensor(x1Local);
            inQueueX2.FreeTensor(x2Local);
            outQueueY.FreeTensor(yLocal);

            PipeBarrier<PIPE_MTE3>(); 
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueueX1, inQueueX2;
    TQue<QuePosition::VECOUT, 1> outQueueY;

    GlobalTensor<T> x1Gm, x2Gm, yGm;
    uint32_t numRow, numCol, blockRows, x2Broadcast, rowWork, rowStart;
    uint32_t ubFactor; 
};

extern "C" __attribute__((noinline)) __aicore__ void add_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR x1 = (GM_ADDR)(args_ptr[0]);
    GM_ADDR x2 = (GM_ADDR)(args_ptr[1]);
    GM_ADDR y  = (GM_ADDR)(args_ptr[2]);

    __gm__ AddOpTilingData* tilingData = (__gm__ AddOpTilingData*)args;

    if (tilingData->dtypeKey == 1) {
        KernelAdd<half> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        op.Process();
    } else if (tilingData->dtypeKey == 2) {
        KernelAdd<float> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        op.Process();
    } else if (tilingData->dtypeKey == 4) {
        KernelAdd<int32_t> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        op.Process();
    } else if (tilingData->dtypeKey == 5) {
        KernelAdd<int64_t> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        op.Process();
    } else {
        KernelAdd<bfloat16_t> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void add()
{
    add_impl(nullptr, nullptr, 0, 0);
}
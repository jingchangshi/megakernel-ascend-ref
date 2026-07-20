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
        x2Broadcast = tiling->x2Broadcast;

        // 计算当前核的任务起始行
        rowStart = tId * blockRows;

        if (rowStart >= numRow) {
            rowWork = 0;
            return;
        } else {
            rowWork = (rowStart + blockRows > numRow) ? (numRow - rowStart) : blockRows;
        }

        // 每次处理一整行，ubFactor 直接等于整行的列数
        ubFactor = numCol;

        x1Gm.SetGlobalBuffer((__gm__ T*)x1 + rowStart * numCol, rowWork * numCol);
        yGm.SetGlobalBuffer((__gm__ T*)y + rowStart * numCol, rowWork * numCol);
        
        if (x2Broadcast) {
            x2Gm.SetGlobalBuffer((__gm__ T*)x2, numCol); 
        } else {
            x2Gm.SetGlobalBuffer((__gm__ T*)x2 + rowStart * numCol, rowWork * numCol);
        }

        // 【自适应对齐】：根据具体实例化类型（int32_t为4，int64_t为8）自动按32字节向上对齐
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

        // 逐行大循环
        for (uint32_t r = 0; r < rowWork; r++) {
            
            uint32_t currChunkElements = numCol;
            uint32_t gmOffset = r * numCol;

            LocalTensor<T> x1Local = inQueueX1.AllocTensor<T>();
            LocalTensor<T> x2Local = inQueueX2.AllocTensor<T>();
            LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();

            // 1. 数据整行无缝搬入
            DataCopy(x1Local, x1Gm[gmOffset], currChunkElements);
            if (!x2Broadcast) {
                DataCopy(x2Local, x2Gm[gmOffset], currChunkElements);
            } else {
                DataCopy(x2Local, x2Gm, currChunkElements);
            }

            // 2. 向量直接相加（编译期自动匹配对应的整型或浮点硬件指令）
            PipeBarrier<PIPE_ALL>();
            Add(yLocal, x1Local, x2Local, currChunkElements);
            PipeBarrier<PIPE_ALL>();

            // 3. 将计算结果整行拷出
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

    // 【新增路由分支】：根据 dtypeKey 实例化对应的类和类型
    if (tilingData->dtypeKey == 1) {
        KernelAdd<half> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        op.Process();
    } else if (tilingData->dtypeKey == 2) {
        KernelAdd<float> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        op.Process();
    } else if (tilingData->dtypeKey == 4) { // 【分支 4：Int32】
        KernelAdd<int32_t> op;
        op.Init(x1, x2, y, tilingData, tId, tCnt);
        op.Process();
    } else if (tilingData->dtypeKey == 5) { // 【分支 5：Int64】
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

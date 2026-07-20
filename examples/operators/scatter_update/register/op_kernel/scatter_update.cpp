#include "kernel_operator.h"
#include "../op_host/scatter_update_tiling.h"

using namespace AscendC;
using namespace mk::operators;

template <typename T>
class KernelScatterUpdate {
public:
    __aicore__ inline void Init(
        GM_ADDR data, GM_ADDR indices, GM_ADDR updates, GM_ADDR y,
        const __gm__ ScatterUpdateTilingData* tiling,
        uint16_t tId, uint16_t tCnt)
    {
        totalRows  = tiling->totalRows;
        updateRows = tiling->updateRows;
        rowSize    = tiling->rowSize;
        indicesDim = tiling->indicesDim;

        dataGm.SetGlobalBuffer((__gm__ T*)data, totalRows * rowSize);
        yGm.SetGlobalBuffer((__gm__ T*)y, totalRows * rowSize);
        indicesGm.SetGlobalBuffer((__gm__ int32_t*)indices, updateRows * indicesDim);
        updatesGm.SetGlobalBuffer((__gm__ T*)updates, updateRows * rowSize);

        uint32_t numCore = (totalRows < (uint32_t)tCnt) ? totalRows : (uint32_t)tCnt;
        uint32_t copyBlockRows = (totalRows + numCore - 1) / numCore;
        copyRowStart = tId * copyBlockRows;
        if (copyRowStart >= totalRows) {
            copyRowWork = 0;
        } else {
            copyRowWork = (copyRowStart + copyBlockRows > totalRows) 
                ? (totalRows - copyRowStart) 
                : copyBlockRows;
        }

        rowBytes = rowSize * sizeof(T);
        // 一次搬 32 行，buffer 最多 64KB
        multipleRows = 64;
        uint32_t maxChunkBytes = rowBytes * multipleRows;
        if (maxChunkBytes > 65535) multipleRows = 65535 / rowBytes;
        if (multipleRows < 1) multipleRows = 1;

        pipe.InitBuffer(inQueueX, 1, rowBytes * multipleRows);

        uint32_t indicesBytes = updateRows * indicesDim * sizeof(int32_t);
        uint32_t alignedIndicesBytes = (indicesBytes + 31) / 32 * 32;
        pipe.InitBuffer(indexBuf, alignedIndicesBytes);

        padParams.isPad = false;
    }

    __aicore__ inline void CopyRows(GlobalTensor<T>& dst, uint32_t dstRow,
                                     GlobalTensor<T>& src, uint32_t srcRow, uint32_t rows)
    {
        uint32_t chunkBytes = rowBytes * rows;
        DataCopyParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint16_t>(chunkBytes);
        params.srcStride = 0;
        params.dstStride = 0;

        LocalTensor<T> buf = inQueueX.AllocTensor<T>();
        DataCopyPad(buf, src[srcRow * rowSize], params, padParams);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(dst[dstRow * rowSize], buf, params);
        PipeBarrier<PIPE_MTE3>();
        inQueueX.FreeTensor(buf);
    }

    __aicore__ inline void CopyRow(GlobalTensor<T>& dst, uint32_t dstRow,
                                    GlobalTensor<T>& src, uint32_t srcRow)
    {
        CopyRows(dst, dstRow, src, srcRow, 1);
    }

    __aicore__ inline void Process()
    {
        // 第一步：多核多行合并拷贝 data → y
        if (copyRowWork > 0) {
            for (uint32_t r = 0; r < copyRowWork; r += multipleRows) {
                uint32_t rows = (r + multipleRows > copyRowWork) ? (copyRowWork - r) : multipleRows;
                CopyRows(yGm, copyRowStart + r, dataGm, copyRowStart + r, rows);
            }
        }
        PipeBarrier<PIPE_ALL>();

        // 第二步：读全部 indices
        LocalTensor<int32_t> idxLocal = indexBuf.Get<int32_t>();
        uint32_t indicesBytes = updateRows * indicesDim * sizeof(int32_t);
        DataCopyParams idxParams;
        idxParams.blockCount = 1;
        idxParams.blockLen = static_cast<uint16_t>(indicesBytes);
        idxParams.srcStride = 0;
        idxParams.dstStride = 0;
        DataCopyPad(idxLocal, indicesGm[0], idxParams, padParams);
        PipeBarrier<PIPE_ALL>();

        // 第三步：只更新自己范围内的行
        uint32_t rangeEnd = copyRowStart + copyRowWork;
        for (uint32_t i = 0; i < updateRows; i++) {
            uint32_t dstRow = static_cast<uint32_t>(idxLocal.GetValue(i * indicesDim));
            if (dstRow >= copyRowStart && dstRow < rangeEnd) {
                CopyRow(yGm, dstRow, updatesGm, i);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueueX;
    TBuf<QuePosition::VECIN> indexBuf;
    GlobalTensor<T> dataGm, yGm, updatesGm;
    GlobalTensor<int32_t> indicesGm;
    uint32_t totalRows, updateRows, rowSize, indicesDim;
    uint32_t copyRowStart, copyRowWork, rowBytes, multipleRows;
    DataCopyPadParams padParams;
};

template class KernelScatterUpdate<float>;
template class KernelScatterUpdate<bfloat16_t>;
template class KernelScatterUpdate<int8_t>;

extern "C" __attribute__((noinline)) __aicore__ void scatter_update_impl(
    __gm__ uint8_t* ios, __gm__ uint8_t* args,
    uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)((__gm__ char*)ios);
    GM_ADDR data    = (GM_ADDR)(args_ptr[0]);
    GM_ADDR indices = (GM_ADDR)(args_ptr[1]);
    GM_ADDR updates = (GM_ADDR)(args_ptr[2]);
    GM_ADDR y       = (GM_ADDR)(args_ptr[3]);

    const __gm__ ScatterUpdateTilingData* tiling = (const __gm__ ScatterUpdateTilingData*)args;
    uint32_t dtypeKey = tiling->dtypeKey;

    if (dtypeKey == 1) {
        KernelScatterUpdate<int8_t> op;
        op.Init(data, indices, updates, y, tiling, tId, tCnt);
        op.Process();
    } else if (dtypeKey == 2) {
        KernelScatterUpdate<bfloat16_t> op;
        op.Init(data, indices, updates, y, tiling, tId, tCnt);
        op.Process();
    } else {
        KernelScatterUpdate<float> op;
        op.Init(data, indices, updates, y, tiling, tId, tCnt);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void scatter_update()
{
    scatter_update_impl(nullptr, nullptr, 0, 0);
}
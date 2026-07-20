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
        totalRows       = tiling->totalRows;
        rowSize         = tiling->rowSize;
        updateRows      = tiling->updateRows;
        indicesDim      = tiling->indicesDim;
        updateBlockRows = tiling->updateBlockRows;
        numCores        = tiling->numCores;

        // 原地更新：data 和 y 指向同一地址
        dataGm.SetGlobalBuffer((__gm__ T*)data, totalRows * rowSize);
        yGm.SetGlobalBuffer((__gm__ T*)data, totalRows * rowSize);
        
        indicesGm.SetGlobalBuffer((__gm__ int32_t*)indices, updateRows * indicesDim);
        updatesGm.SetGlobalBuffer((__gm__ T*)updates, updateRows * rowSize);

        // ===== 计算当前核负责的更新行范围 =====
        updateStart = tId * updateBlockRows;
        if (updateStart >= updateRows) {
            updateWork = 0;
        } else {
            updateWork = (updateStart + updateBlockRows > updateRows) 
                ? (updateRows - updateStart) 
                : updateBlockRows;
        }

        rowBytes = rowSize * sizeof(T);
        multipleRows = 32;
        uint32_t maxChunkBytes = rowBytes * multipleRows;
        if (maxChunkBytes > 65535) multipleRows = 65535 / rowBytes;
        if (multipleRows < 1) multipleRows = 1;

        // ===== 缓冲区大小只需要 updateWork 行，而不是全部 updateRows =====
        // 但为了简单，保持原大小，或者可以动态调整
        pipe.InitBuffer(inQueueX, 1, rowBytes * multipleRows);

        // ===== indices 缓冲区：只需要 updateWork * indicesDim 大小 =====
        uint32_t indicesBytes = updateWork * indicesDim * sizeof(int32_t);
        if (indicesBytes == 0) indicesBytes = 1;  // 防止 0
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
        // ===== 如果没有工作，直接返回 =====
        if (updateWork == 0) {
            return;
        }

        // ===== 第一步：只读取当前核负责的 indices 部分 =====
        // 每个核只读取 [updateStart, updateStart + updateWork) 范围的 indices
        LocalTensor<int32_t> idxLocal = indexBuf.Get<int32_t>();
        uint32_t indicesBytes = updateWork * indicesDim * sizeof(int32_t);
        DataCopyParams idxParams;
        idxParams.blockCount = 1;
        idxParams.blockLen = static_cast<uint16_t>(indicesBytes);
        idxParams.srcStride = 0;
        idxParams.dstStride = 0;
        // 关键：从 updateStart * indicesDim 开始读取
        DataCopyPad(idxLocal, indicesGm[updateStart * indicesDim], idxParams, padParams);
        PipeBarrier<PIPE_ALL>();

        // ===== 第二步：处理当前核负责的更新行 =====
        // 使用本地索引 i 从 0 到 updateWork
        for (uint32_t i = 0; i < updateWork; i++) {
            // 获取要更新的目标行（从本地 idxLocal 读取）
            uint32_t dstRow = static_cast<uint32_t>(idxLocal.GetValue(i * indicesDim));
            // 直接从 updates 拷贝到 data 对应行
            // updates 的全局索引是 updateStart + i
            CopyRow(dataGm, dstRow, updatesGm, updateStart + i);
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQueueX;
    TBuf<QuePosition::VECIN> indexBuf;
    GlobalTensor<T> dataGm, yGm, updatesGm;
    GlobalTensor<int32_t> indicesGm;
    
    uint32_t totalRows;
    uint32_t rowSize;
    uint32_t updateRows;
    uint32_t indicesDim;
    uint32_t updateBlockRows;
    uint32_t numCores;
    uint32_t updateStart;
    uint32_t updateWork;
    uint32_t rowBytes;
    uint32_t multipleRows;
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
#include "swiglu_forward_tiling.h"
#include "swiglu_forward_backward_common_tiling.h"
#include "tiling_data.h"

namespace TileOps {
uint32_t SwiGluForwardTiling(std::vector<int64_t> inShape, void *inData, void *outData, const uint32_t dataType,
                           SwiGluForwardTilingData &tilingData, const uint32_t tileCount, const uint32_t dim)
{
    uint32_t totalCore = tileCount;
    uint32_t ubSize = 192 * 1024;
    if (totalCore >= MAX_CORE_NUMBER || ubSize <= UB_RESERVED_BUFF) {
        return 1;
    }
    int32_t inDim = dim;
    if (inDim < 0) {
        inDim += static_cast<int32_t>(inShape.size());
    }

    if (!SetTotalShape<SwiGluForwardTilingData *>(inShape, inDim, &tilingData)) {
        return 1;
    }

    uint64_t dataNumPerCore = CalDataPerCore<SwiGluForwardTilingData *>(totalCore, dataType, &tilingData);
    bool isGrad = false; // 正向
    bool isSuccess = CalDataPerLoop<SwiGluForwardTilingData *>(ubSize, dataNumPerCore, dataType, &tilingData, isGrad);
    if (!isSuccess) {
        return 1;
    }
    tilingData.inData = inData;
    tilingData.outData = outData;
    tilingData.dataType = dataType;
    return 0;
}
} // namespace TileOps
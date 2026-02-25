#ifndef ASCEND_OP_SWIGLU_TILING_H
#define ASCEND_OP_SWIGLU_TILING_H
#include "tiling_data.h"
#include <vector>
namespace TileOps {
    uint32_t SwiGluForwardTiling(std::vector<int64_t> inShape, void *inData, void *outData, const uint32_t dataType,
    SwiGluForwardTilingData &tilingData, const uint32_t tileCount, const uint32_t dim);
} // namespace TileOps
#endif // ASCEND_OP_SWIGLU_TILING_H

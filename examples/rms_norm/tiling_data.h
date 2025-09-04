#ifndef ASCEND_OPS_RMSNORMFORWARD_TILING_DATA_H
#define ASCEND_OPS_RMSNORMFORWARD_TILING_DATA_H

#include <cstdint>

namespace AsdOps {
constexpr uint32_t UB_SIZE = 192 * 1024;

struct RmsNormForwardTilingData {
    uint32_t numRow;
    uint32_t numCol;
    uint32_t blockFactor;
    uint32_t rowFactor;
    uint32_t ubFactor;
    float epsilon;
    float avgFactor;
};

}  // namespace AsdOps

#endif
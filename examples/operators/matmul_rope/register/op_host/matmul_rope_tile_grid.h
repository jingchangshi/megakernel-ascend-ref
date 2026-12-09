#ifndef MEGAKERNEL_MATMUL_ROPE_TILE_GRID_H
#define MEGAKERNEL_MATMUL_ROPE_TILE_GRID_H

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>
#include "../../../common/tile_metric.h"
#include "matmul_rope_tiling.h"

namespace mk::operators {

// L0C ping-pong capacity (64KB): Align(tBs, 16) * baseN(128) * 4B <= 64KB -> tBs <= 128.
inline constexpr uint32_t kMatmulRopeMaxTileBs = 128;

inline void FillMatmulRopeTileGrid(matmulRope::MatmulRopeTilingData &tilingData) {
    const auto tileInfo =
        tile2DMesh(static_cast<int32_t>(tilingData.bs),
            static_cast<int32_t>(tilingData.numHead),
            CORE_NUM);
    tilingData.tBs = tilingData.bs / static_cast<uint32_t>(tileInfo.first);
    if (tilingData.tBs > kMatmulRopeMaxTileBs) {
        tilingData.tBs = kMatmulRopeMaxTileBs;
    }
    if (tilingData.tBs == 0 && tilingData.bs > 0) {
        tilingData.tBs = 1;
    }
    tilingData.tNumHead = tilingData.numHead / static_cast<uint32_t>(tileInfo.second);
    if (tilingData.tNumHead == 0 && tilingData.numHead > 0) {
        tilingData.tNumHead = 1;
    }
}

// Each tile covers [startT, startT+tileBs) x [startN, startN+tileM), storing a
// dense [tileBs, tileM * matmulK] BF16 slab in WorkSpace. Partition each batch
// band of height tileBs by head window startN so tail batch tiles never alias.
inline uint64_t MatmulRopeTileWorkspaceOffsetElems(
    uint32_t startT,
    uint32_t numHead,
    uint32_t startN,
    uint32_t tileBs,
    uint32_t matmulK) {
    return (static_cast<uint64_t>(startT) * numHead +
            static_cast<uint64_t>(startN) * tileBs) *
           static_cast<uint64_t>(matmulK);
}

}  // namespace mk::operators

#endif  // MEGAKERNEL_MATMUL_ROPE_TILE_GRID_H

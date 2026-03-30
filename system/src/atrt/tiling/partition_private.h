#pragma once

#include <vector>

#include "atrt/graph/graph.h"
#include "atrt/tiling/tile_graph.h"
#include "tiling/tile_meta_private.h"
#include "tiling/tile_partition_private.h"

namespace mk {

struct TilingResult {
    TileGraph tileGraph;
    std::vector<TileOpMeta> tileMetaByOp;
    std::vector<std::pair<uint32_t, uint32_t>> opTileRanges;
};

TilePartitionPlan partitionTileOp(const TilePartitionContext &ctx);

} // namespace mk

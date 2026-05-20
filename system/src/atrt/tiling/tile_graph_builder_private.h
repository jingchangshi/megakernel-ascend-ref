#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "atrt/graph/graph.h"
#include "atrt/tiling/tile_graph.h"
#include "tiling/tile_meta_private.h"

namespace mk {

struct TilingResult {
    TileGraph tileGraph;
    std::vector<OpTileMeta> opTileMetaByOp;
    std::vector<std::pair<uint32_t, uint32_t>> opTileRanges;
};

struct TileGraphBuildOptions {
    uint64_t max_full_edges{1000000};
};

void buildTileGraphEdges(const OpGraph &g,
    TilingResult &tiling,
    std::vector<std::pair<int, int>> &coarseBinding,
    const TileGraphBuildOptions &opts = {});

} // namespace mk

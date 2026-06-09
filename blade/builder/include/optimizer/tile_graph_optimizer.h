#pragma once

#include "tiling/tile_graph.h"
#include "graph/graph.h"

namespace mk {

struct TileGraphOptimizeOptions {
    bool enableTransitiveReduction{true};
    uint32_t maxNodesForTr{200000};
};


void optimizeTileGraph(OpGraph &g, TileGraph &tg, std::vector<std::pair<int, int>> &coarseBinding, const TileGraphOptimizeOptions &opts = {});

} // namespace mk

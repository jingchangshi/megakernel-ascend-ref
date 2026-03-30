#pragma once

#include "atrt/tiling/tile_graph.h"

namespace mk {

struct TileGraphOptimizeOptions {
    bool enableTransitiveReduction{true};
    uint32_t maxNodesForTr{200000};
};

void optimizeTileGraph(TileGraph &g, const TileGraphOptimizeOptions &opts = {});

} // namespace mk

#pragma once

#include "atrt/tiling/tile_graph.h"

namespace mk {

struct TileGraphOptimizeOptions {
    bool enable_transitive_reduction{true};
    uint32_t max_nodes_for_tr{200000};
};

void optimize_tile_graph(TileGraph &g, const TileGraphOptimizeOptions &opts = {});

} // namespace mk

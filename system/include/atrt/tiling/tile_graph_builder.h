#pragma once

#include <cstdint>

#include "atrt/graph/graph.h"
#include "atrt/tiling/tiler.h"

namespace mk {

struct TileGraphBuildOptions {
    uint64_t max_full_edges{1000000};
};

void build_tile_graph_edges(const OpGraph &g,
    TilingResult &tiling,
    const TileGraphBuildOptions &opts = {});

} // namespace mk

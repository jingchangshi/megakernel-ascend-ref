#pragma once

#include <cstdint>

#include "atrt/graph/graph.h"
#include "tiling/partition_private.h"

namespace mk {

struct TileGraphBuildOptions {
    uint64_t max_full_edges{1000000};
};

void buildTileGraphEdges(const OpGraph &g,
    TilingResult &tiling,
    const TileGraphBuildOptions &opts = {});

} // namespace mk

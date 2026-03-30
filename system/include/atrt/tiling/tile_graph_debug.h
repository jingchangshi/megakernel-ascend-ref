#pragma once

#include <iosfwd>

#include "atrt/tiling/tile_graph.h"

namespace mk {

struct TileGraphDumpOptions {
    bool showNodes{true};
    bool showEdges{true};
    bool showOpSummary{true};
    size_t maxEdges{200};
};

void dumpTileGraph(const TileGraph &g, std::ostream &os,
    const TileGraphDumpOptions &opts = {});

} // namespace mk

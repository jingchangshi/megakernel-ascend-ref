#pragma once

#include <iosfwd>

#include "atrt/tiling/tile_graph.h"

namespace mk {

struct TileGraphDumpOptions {
    bool show_nodes{true};
    bool show_edges{true};
    bool show_op_summary{true};
    size_t max_edges{200};
};

void dump_tile_graph(const TileGraph &g, std::ostream &os,
    const TileGraphDumpOptions &opts = {});

} // namespace mk

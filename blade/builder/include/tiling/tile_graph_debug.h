#pragma once

#include <cstddef>
#include <iosfwd>
#include <string>

#include "tiling/tile_graph.h"

namespace mk {

struct OpGraph;

struct TileGraphDumpOptions {
    bool showNodes{true};
    bool showEdges{true};
    bool showOpSummary{true};
    size_t maxEdges{200};
};

void dumpTileGraph(const TileGraph &g, std::ostream &os,
    const TileGraphDumpOptions &opts = {});

// Options for the op-level Graphviz DOT view. Real tile nodes are grouped by
// opId, while every virtual node is kept as an independent graph node.
struct TileGraphDotOptions {
    bool showLegend{true};
    bool showHiddenEdges{true};
    bool showTileEdgeCounts{true};
    std::string graphName{"TileGraph"};
};

// Emit an op-level DOT graph. This overload labels real nodes with their opId.
void dumpTileGraphDot(const TileGraph &g, std::ostream &os,
    const TileGraphDotOptions &opts = {});

// Emit an op-level DOT graph with op name/type details from the OpGraph.
void dumpTileGraphDot(const OpGraph &opGraph, const TileGraph &g,
    std::ostream &os, const TileGraphDotOptions &opts = {});

} // namespace mk

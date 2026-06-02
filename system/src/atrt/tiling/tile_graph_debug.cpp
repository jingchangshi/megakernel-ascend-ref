#include "atrt/tiling/tile_graph_debug.h"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <map>

namespace mk {

void dumpTileGraph(const TileGraph &g, std::ostream &os,
    const TileGraphDumpOptions &opts) {
    os << "TileGraph: nodes=" << g.nodes.size() << " edges=" << g.edges.size() << "\n";

    if (opts.showOpSummary) {
        std::map<uint16_t, uint32_t> counts;
        for (const auto &n : g.nodes)
            counts[n.opId] += 1;
        os << "Op summary:";
        for (const auto &kv : counts) {
            os << " op" << kv.first << "=" << kv.second;
        }
        os << "\n";
    }

    // if (opts.showNodes) {
    //     os << "Nodes:\n";
    //     for (const auto &n : g.nodes) {
    //         os << "  id=" << n.id << " op=" << n.opId << " tile=" << n.tileId << "\n";
    //     }
    // }

    // if (opts.showEdges) {
    //     os << "Edges (max " << opts.maxEdges << "):\n";
    //     size_t limit = std::min(opts.maxEdges, g.edges.size());
    //     for (size_t i = 0; i < limit; ++i) {
    //         const auto &e = g.edges[i];
    //         os << "  " << e.src << " -> " << e.dst
    //            << " origin=" << (e.origin == EdgeOrigin::Exact ? "exact" : "cons") << "\n";
    //     }
    //     if (g.edges.size() > limit) {
    //         os << "  ... " << (g.edges.size() - limit) << " more edges\n";
    //     }
    // }
}

} // namespace mk

#include "tiling/tile_graph_debug.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>

#include "graph/graph.h"

namespace mk {

namespace {

constexpr uint16_t kVirtualOpId = UINT16_MAX;

const char *edgeOriginName(EdgeOrigin origin) {
    switch (origin) {
    case EdgeOrigin::Exact:
        return "exact";
    case EdgeOrigin::Conservative:
        return "conservative";
    case EdgeOrigin::Hidden:
        return "hidden";
    }
    return "unknown";
}

std::string dotEscape(const std::string &text) {
    std::string escaped;
    escaped.reserve(text.size());
    for (char ch : text) {
        switch (ch) {
        case '\\':
            escaped += "\\\\";
            break;
        case '"':
            escaped += "\\\"";
            break;
        case '\n':
            escaped += "\\n";
            break;
        case '\r':
            break;
        default:
            escaped += ch;
            break;
        }
    }
    return escaped;
}

struct DotNodeKey {
    bool isVirtual{false};
    uint32_t id{0};

    bool operator<(const DotNodeKey &other) const {
        return std::tie(isVirtual, id) < std::tie(other.isVirtual, other.id);
    }
};

std::string dotNodeId(const DotNodeKey &key) {
    return key.isVirtual ? "virtual_" + std::to_string(key.id)
                         : "op_" + std::to_string(key.id);
}

DotNodeKey dotNodeKey(const TileNode &node, uint32_t nodeIndex) {
    if (node.opId == kVirtualOpId) {
        // All virtual nodes deliberately share UINT16_MAX as opId. The tile
        // graph index is their stable instance identity for this graph.
        return {true, nodeIndex};
    }
    return {false, node.opId};
}

const OpNode *findOp(const OpGraph *opGraph, uint32_t opId) {
    if (opGraph == nullptr) {
        return nullptr;
    }
    if (opId < opGraph->ops.size() &&
        opGraph->ops[opId].id == static_cast<int>(opId)) {
        return &opGraph->ops[opId];
    }
    for (const auto &op : opGraph->ops) {
        if (op.id == static_cast<int>(opId)) {
            return &op;
        }
    }
    return nullptr;
}

struct DotEdgeKey {
    DotNodeKey src;
    DotNodeKey dst;
    EdgeOrigin origin{EdgeOrigin::Exact};

    bool operator<(const DotEdgeKey &other) const {
        return std::tie(src, dst, origin) <
               std::tie(other.src, other.dst, other.origin);
    }
};

std::string edgeLabel(const DotEdgeKey &edge, size_t count,
    bool showTileEdgeCounts) {
    std::string label;
    if (edge.origin == EdgeOrigin::Hidden) {
        label = "hidden";
    } else {
        label = edge.origin == EdgeOrigin::Exact ? "precision" : "conservative";
    }
    if (showTileEdgeCounts) {
        label += " x" + std::to_string(count);
    }
    return label;
}

void emitEdgeAttributes(std::ostream &os, const DotEdgeKey &edge,
    size_t count, bool showTileEdgeCounts) {
    os << "label=\"" << edgeLabel(edge, count, showTileEdgeCounts) << "\"";
    if (edge.origin == EdgeOrigin::Hidden) {
        os << ", color=\"#9E9E9E\", fontcolor=\"#757575\", style=dotted";
    } else if (edge.origin == EdgeOrigin::Conservative) {
        os << ", color=\"#E67E22\", fontcolor=\"#B85C00\", style=dashed";
    } else {
        os << ", color=\"#2E8B57\", fontcolor=\"#237044\"";
    }
}

void emitLegend(std::ostream &os) {
    os << "  subgraph cluster_legend {\n"
          "    label=\"Edge semantics\"; color=\"#D0D0D0\"; fontsize=10;\n"
          "    legend_src [shape=point, width=0.05, label=\"\"];\n"
          "    legend_precision [shape=plaintext, label=\"precision\"];\n"
          "    legend_conservative [shape=plaintext, label=\"conservative\"];\n"
          "    legend_hidden [shape=plaintext, label=\"hidden\"];\n"
          "    legend_src -> legend_precision [color=\"#2E8B57\"];\n"
          "    legend_src -> legend_conservative [color=\"#E67E22\", style=dashed];\n"
          "    legend_src -> legend_hidden [color=\"#9E9E9E\", style=dotted];\n"
          "  }\n";
}

void dumpTileGraphDotImpl(const OpGraph *opGraph, const TileGraph &g,
    std::ostream &os, const TileGraphDotOptions &opts) {
    std::map<uint32_t, size_t> opTileCounts;
    std::map<uint32_t, const TileNode *> virtualNodes;
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        const auto &node = g.nodes[i];
        if (node.opId == kVirtualOpId) {
            virtualNodes.emplace(static_cast<uint32_t>(i), &node);
        } else {
            ++opTileCounts[node.opId];
        }
    }

    std::map<DotEdgeKey, size_t> aggregatedEdges;
    size_t invalidEdges = 0;
    for (const auto &edge : g.edges) {
        if (edge.origin == EdgeOrigin::Hidden && !opts.showHiddenEdges) {
            continue;
        }
        if (edge.src >= g.nodes.size() || edge.dst >= g.nodes.size()) {
            ++invalidEdges;
            continue;
        }
        const auto src = dotNodeKey(g.nodes[edge.src], edge.src);
        const auto dst = dotNodeKey(g.nodes[edge.dst], edge.dst);
        ++aggregatedEdges[{src, dst, edge.origin}];
    }

    os << "digraph \"" << dotEscape(opts.graphName) << "\" {\n"
          "  rankdir=LR;\n"
          "  graph [bgcolor=\"white\", fontname=\"Helvetica\", labelloc=t];\n"
          "  node [fontname=\"Helvetica\", fontsize=10];\n"
          "  edge [fontname=\"Helvetica\", fontsize=9, arrowsize=0.7];\n";

    for (const auto &entry : opTileCounts) {
        const uint32_t opId = entry.first;
        std::ostringstream label;
        label << "op " << opId;
        if (const auto *op = findOp(opGraph, opId)) {
            if (!op->name.empty()) {
                label << "\nopName: " << op->name;
            }
        }
        label << "\ntiles: " << entry.second;
        os << "  \"op_" << opId << "\" [label=\"" << dotEscape(label.str())
           << "\", shape=box, style=\"rounded,filled\", fillcolor=\"#EAF2F8\", "
              "color=\"#5B8DB8\"];\n";
    }

    for (const auto &entry : virtualNodes) {
        const uint32_t nodeIndex = entry.first;
        const auto &node = *entry.second;
        std::ostringstream label;
        label << "V" << nodeIndex;
        std::ostringstream tooltip;
        tooltip << "virtual node, instance=" << nodeIndex;
        if (node.id != nodeIndex) {
            tooltip << ", graphId=" << node.id;
        }
        tooltip << ", tileId=" << node.tileId << ", opId=UINT16_MAX";
        os << "  \"virtual_" << nodeIndex << "\" [label=\""
           << dotEscape(label.str())
           << "\", tooltip=\"" << dotEscape(tooltip.str())
           << "\", shape=diamond, fixedsize=true, width=0.55, height=0.4, "
              "fontsize=8, margin=0, style=filled, fillcolor=\"#FFF4CC\", "
              "color=\"#C49A00\"];\n";
    }

    for (const auto &entry : aggregatedEdges) {
        const auto &edge = entry.first;
        os << "  \"" << dotNodeId(edge.src) << "\" -> \""
           << dotNodeId(edge.dst) << "\" [";
        emitEdgeAttributes(os, edge, entry.second, opts.showTileEdgeCounts);
        os << "];\n";
    }

    if (invalidEdges != 0) {
        os << "  // Skipped " << invalidEdges
           << " edge(s) with an out-of-range tile node index.\n";
    }
    if (opts.showLegend) {
        emitLegend(os);
    }
    os << "}\n";
}

} // namespace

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
 
    if (opts.showNodes) {
        os << "Nodes:\n";
        for (const auto &n : g.nodes) {
            os << "  id=" << n.id << " op=" << n.opId << " tile=" << n.tileId << "\n";
        }
    }
 
    if (opts.showEdges) {
        os << "Edges (max " << opts.maxEdges << "):\n";
        size_t limit = std::min(opts.maxEdges, g.edges.size());
        for (size_t i = 0; i < limit; ++i) {
            const auto &e = g.edges[i];
            os << "  " << e.src << " -> " << e.dst
               << " origin=" << edgeOriginName(e.origin) << "\n";
        }
        if (g.edges.size() > limit) {
            os << "  ... " << (g.edges.size() - limit) << " more edges\n";
        }
    }
}

void dumpTileGraphDot(const TileGraph &g, std::ostream &os,
    const TileGraphDotOptions &opts) {
    dumpTileGraphDotImpl(nullptr, g, os, opts);
}

void dumpTileGraphDot(const OpGraph &opGraph, const TileGraph &g,
    std::ostream &os, const TileGraphDotOptions &opts) {
    dumpTileGraphDotImpl(&opGraph, g, os, opts);
}

} // namespace mk
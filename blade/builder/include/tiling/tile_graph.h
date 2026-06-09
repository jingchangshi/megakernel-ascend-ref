#pragma once

#include <cstdint>
#include <vector>

namespace mk {

enum class EdgeOrigin : uint8_t {
    Exact,
    Conservative,
    Hidden,
};

struct TileNode {
    uint32_t id{0};
    uint16_t opId{0};
    uint32_t tileId{0};
    uint16_t outputIndex{0};
};

struct TileEdge {
    uint32_t src{0};
    uint32_t dst{0};
    EdgeOrigin origin{EdgeOrigin::Exact};
};

struct TileGraph {
    std::vector<TileNode> nodes;
    std::vector<TileEdge> edges;

    uint32_t nodeCount() const { return static_cast<uint32_t>(nodes.size()); }
};

} // namespace mk

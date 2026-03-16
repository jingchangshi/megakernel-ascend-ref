#pragma once

#include <cstdint>
#include <vector>

namespace mk {

enum class EdgeOrigin : uint8_t { Exact,
    Conservative };

struct TileNode {
    uint32_t id{0};
    uint16_t op_id{0};
    uint32_t tile_id{0};
};

struct TileEdge {
    uint32_t src{0};
    uint32_t dst{0};
    EdgeOrigin origin{EdgeOrigin::Exact};
};

struct TileGraph {
    std::vector<TileNode> nodes;
    std::vector<TileEdge> edges;

    uint32_t node_count() const { return static_cast<uint32_t>(nodes.size()); }
};

} // namespace mk

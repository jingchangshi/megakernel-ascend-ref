#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mk {

enum class TilePartitionSpace : uint8_t {
    LoopSpace,
    Coarse,
};

struct TileSpan {
    int64_t offset{0};
    int64_t extent{0};
};

struct TileDescriptor {
    std::vector<TileSpan> spans;
};

struct TilePartitionPlan {
    TilePartitionSpace space{TilePartitionSpace::Coarse};
    std::vector<TileDescriptor> tiles;
};

struct TilePartitionContext {
    const std::string &category;
    const std::vector<int64_t> &loopBounds;
    const std::vector<int32_t> &tileLoops;
    const std::vector<int64_t> &tileSizes;
};

TilePartitionPlan makeRegularLoopPartition(
    const std::vector<int64_t> &loopBounds,
    const std::vector<int32_t> &tileLoops,
    const std::vector<int64_t> &tileSizes);

TilePartitionPlan makeCoarsePartition();

} // namespace mk

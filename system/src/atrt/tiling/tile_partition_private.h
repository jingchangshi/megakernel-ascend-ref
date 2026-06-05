#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mk {

enum class TilePartitionSpace : uint8_t {
    Regular,
    Irregular,
    Repeated,
};

struct TileSpan {
    int64_t offset{0};
    int64_t extent{0};
};

struct TileDescriptor {
    std::vector<TileSpan> spans;
};

struct TilePartitionPlan {
    TilePartitionSpace space{TilePartitionSpace::Regular};
    std::vector<TileDescriptor> tiles;
};

TilePartitionPlan makeRegularPartition(
    const std::vector<int64_t> &dimExtents,
    const std::vector<int64_t> &tileSizes);

TilePartitionPlan makeIrregularPartition(
    const std::vector<int64_t> &dimExtents,
    const std::vector<std::vector<int64_t>> &splitsByDim);

TilePartitionPlan makeRepeatedPartition(
    const std::vector<int64_t> &dimExtents,
    const std::vector<int64_t> &tileSizes,
    uint32_t repeat);

} // namespace mk

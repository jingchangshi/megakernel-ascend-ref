#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "atrt/graph/tile_spec.h"
#include "tiling/tile_partition_private.h"

namespace mk {

struct OutputTileMeta {
    std::string outputName;
    int outputTensorId{0};
    std::vector<std::string> tileDimNames;
    std::vector<int64_t> dimExtents;
    std::vector<InputRegionMap> inputRegions;
    TilePartitionPlan partition;
    uint32_t tileStart{0};
    uint32_t tileCount{0};
};

struct OpTileMeta {
    bool coarse{false};
    std::vector<OutputTileMeta> outputs;
    uint32_t totalTileCount{0};
    uint32_t tileStart{0};
};

} // namespace mk

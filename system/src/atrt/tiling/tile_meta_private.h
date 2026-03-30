#pragma once

#include <cstdint>
#include <vector>

#include "graph/op_ir.h"
#include "tiling/tile_partition_private.h"

namespace mk {

struct TileTensorBindingMeta {
    int tensorId{0};
    Shape viewShape;
    AffineMap sourceMap;
    std::vector<TileAxisBinding> axisBindings;
};

struct TileOpMeta {
    bool coarse{false};
    std::vector<IteratorType> iteratorTypes;
    std::vector<int64_t> loopBounds;
    std::vector<int64_t> symbolValues;
    std::vector<TileTensorBindingMeta> inputs;
    std::vector<TileTensorBindingMeta> outputs;
    TilePartitionPlan partition;
    uint32_t tileStart{0};
    uint32_t tileCount{0};
};

} // namespace mk

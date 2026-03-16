#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "atrt/graph/op.h"
#include "atrt/graph/tensor.h"

namespace mk {

enum class TilePartitionSpace : uint8_t {
    LoopSpace,
    OutputSpace,
};

struct TileSpan {
    int64_t offset{0};
    int64_t extent{0};
};

struct TileDescriptor {
    std::vector<TileSpan> spans;
};

struct TilePartitionPlan {
    TilePartitionSpace space{TilePartitionSpace::OutputSpace};
    std::vector<TileDescriptor> tiles;
};

struct TilePartitionContext {
    const std::string &category;
    const std::vector<TensorDesc> &inputs;
    const std::vector<TensorDesc> &outputs;
    const std::vector<int64_t> &tile_sizes;
    const OpAttributes &attrs;
    const LinalgOpInfo *linalg{nullptr};
};

TilePartitionPlan make_regular_output_partition(
    const TensorDesc &output,
    const std::vector<int64_t> &tile_sizes);

TilePartitionPlan make_regular_loop_partition(
    const std::vector<int64_t> &loop_bounds,
    const std::vector<int64_t> &tile_sizes);

} // namespace mk

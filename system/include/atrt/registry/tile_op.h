#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace mk {

struct TileOpArgsBase {
    const void *const *input_ptrs{nullptr};
    void *const *output_ptrs{nullptr};
    uint16_t input_count{0};
    uint16_t output_count{0};
};

struct TileOpIoPlan {
    std::vector<int> input_tensor_ids;
    std::vector<int> output_tensor_ids;
};

static_assert(std::is_standard_layout_v<TileOpArgsBase>,
    "TileOpArgsBase must be standard-layout");
static_assert(std::is_trivially_copyable_v<TileOpArgsBase>,
    "TileOpArgsBase must be trivially copyable");

} // namespace mk

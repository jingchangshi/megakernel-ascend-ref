#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mk {

inline constexpr size_t kOpHandleIoCapacity = 16;

struct TileOpIoPlan {
    std::vector<int> inputTensorIds;
    std::vector<int> outputTensorIds;
};

} // namespace mk

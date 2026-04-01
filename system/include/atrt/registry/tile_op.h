#pragma once

#include <vector>

namespace mk {
struct TileOpIoPlan {
    std::vector<int> inputTensorIds;
    std::vector<int> outputTensorIds;
};

} // namespace mk

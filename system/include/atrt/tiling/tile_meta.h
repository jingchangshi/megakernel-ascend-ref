#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "atrt/graph/op.h"

namespace mk {

struct TileMetaTable {
    std::optional<LinalgOpInfo> linalg;
    std::vector<int64_t> symbol_values; // resolved symbol values
};

} // namespace mk

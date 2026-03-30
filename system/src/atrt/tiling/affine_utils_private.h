#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "atrt/graph/tensor.h"

namespace mk {

inline std::vector<int64_t> defaultTileSizesForRank(size_t rank) {
    std::vector<int64_t> tile_sizes(rank, 1);
    if (rank == 0) {
        return tile_sizes;
    }
    if (rank == 1) {
        tile_sizes[0] = 128;
        return tile_sizes;
    }
    tile_sizes[0] = 64;
    tile_sizes[1] = 64;
    return tile_sizes;
}

inline void validateAffineMap(const AffineMap &map,
    size_t rank,
    int32_t numDims,
    int32_t numSymbols,
    const std::string &owner_name) {
    if (map.numDims != numDims) {
        throw std::runtime_error("affine map numDims mismatch for: " + owner_name);
    }
    if (map.numSymbols != numSymbols) {
        throw std::runtime_error("affine map numSymbols mismatch for: " + owner_name);
    }
    if (map.results.size() != rank) {
        throw std::runtime_error("affine map results rank mismatch for: " + owner_name);
    }
}

} // namespace mk

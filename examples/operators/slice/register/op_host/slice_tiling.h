#ifndef SLICE_TILING_H
#define SLICE_TILING_H

#include <cstdint>

namespace mk::operators {

struct SliceTilingData {
    uint32_t totalRows;
    uint32_t xColStride;
    uint32_t blockRows;
};

} // namespace mk::operators

#endif
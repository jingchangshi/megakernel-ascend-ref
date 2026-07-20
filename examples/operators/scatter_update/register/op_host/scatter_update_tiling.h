#ifndef SCATTER_UPDATE_TILING_H
#define SCATTER_UPDATE_TILING_H

#include <cstdint>

namespace mk::operators {

struct ScatterUpdateTilingData {
    uint32_t totalRows;
    uint32_t updateRows;
    uint32_t rowSize;
    uint32_t indicesDim;
    uint32_t dtypeSize;
    uint32_t dtypeKey;
};

} // namespace mk::operators

#endif
#ifndef SCATTER_UPDATE_TILING_H
#define SCATTER_UPDATE_TILING_H

#include <cstdint>

namespace mk::operators {

struct ScatterUpdateTilingData {
    uint32_t totalRows;      // data 总行数 M
    uint32_t rowSize;        // 每行大小 N
    uint32_t updateRows;     // 更新总行数 K
    uint32_t indicesDim;     // indices 维度 (1)
    uint32_t dtypeSize;      // 数据类型大小
    uint32_t dtypeKey;       // 数据类型 key
    uint32_t updateBlockRows; // 每个核处理的更新行数
    uint32_t numCores;       // 总核数
};

} // namespace mk::operators

#endif
#ifndef RESHAPE_TILING_H
#define RESHAPE_TILING_H

#include <cstdint>
#include <vector>

namespace mk::operators {

struct ReshapeTilingData {
    uint32_t totalElements;     // 总元素数
    uint32_t dtypeSize;         // 数据类型大小
    uint32_t dtypeKey;          // 数据类型 key
    uint32_t numCores;          // 核数
    uint32_t numDims;           // 输出维度数
    // 最多支持 8 维
    uint32_t dim0;
    uint32_t dim1;
    uint32_t dim2;
    uint32_t dim3;
    uint32_t dim4;
    uint32_t dim5;
    uint32_t dim6;
    uint32_t dim7;
};

} // namespace mk::operators

#endif
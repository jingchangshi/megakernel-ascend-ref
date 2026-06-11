//
// Created by x00464572 on 2025/11/20.
//

#ifndef ALLREDUCE_TILING_H
#define ALLREDUCE_TILING_H
#include <cstdint>

struct AllReduceTilingData {
    uint32_t len;
    uint32_t rank;
    uint32_t rankSize;
    uint32_t useShmem;
};
#endif //ALLREDUCE_TILING_H

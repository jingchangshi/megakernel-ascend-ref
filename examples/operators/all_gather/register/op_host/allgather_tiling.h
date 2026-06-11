#ifndef ALLGATHER_TILING_H
#define ALLGATHER_TILING_H
#include <cstdint>

struct AllGatherTilingData {
    uint32_t len;
    uint32_t rank;
    uint32_t rankSize;
    uint32_t useShmem;
};

#endif

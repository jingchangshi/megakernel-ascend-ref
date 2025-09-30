#ifndef RESHAPE_AND_CACHE_TILING_DATA_H_
#define RESHAPE_AND_CACHE_TILING_DATA_H_

#include <cstdint>

enum DATA_TYPE {
    TENSOR_DTYPE_FLOAT16 = 0,
    TENSOR_DTYPE_BF16 = 1,
    TENSOR_DTYPE_INT8 = 2,
};

struct ReshapeAndCacheTilingData {
    void *keyIn;
    void *valueIn;
    void *keyCacheIn;
    void *valueCacheIn;
    void *slotMapping;
    void *keyCacheOut;
    void *valueCacheOut;
    uint32_t numTokens;
    uint32_t numHeads;
    uint32_t headSizeK;
    uint32_t headSizeV;
    uint32_t typeByte;
    uint32_t tilingKey;
};
#endif // RESHAPE_AND_CACHE_TILING_DATA_H_

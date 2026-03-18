#ifndef RESHAPE_AND_CACHE_TILING_H
#define RESHAPE_AND_CACHE_TILING_H
#include <vector>
#include "reshape_and_cache_tiling_data.h"

void PrintTiling(const ReshapeAndCacheTilingData tilingData);

uint32_t ReshapeAndCacheTilingND(void *keyIn, void *valueIn, void *keyCacheIn, void *valueCacheIn, void *slotMapping,
                                void *keyCacheOut, void *valueCacheOut, 
                                std::vector<uint64_t> kShape, std::vector<uint64_t> vShape, uint64_t dataType,
                                uint32_t &tileCount, ReshapeAndCacheTilingData &tilingData,
                                uint32_t offsetK, uint32_t offsetV, uint32_t strideK, uint32_t strideV);
#endif // RESHAPE_AND_CACHE_TILING_H

#ifndef ROPE_TILING_H
#define ROPE_TILING_H
#include <vector>
#include "rope_tiling_data.h"

void PrintTiling(const RopeWithSinCosCacheTilingData tilingData);

uint32_t TilingRopeWithSinCosCache(void *position, void *query, void *key, void *cosSinCache,
                                void *queryOut, void *keyOut, uint64_t numQHeads, uint64_t numKHeads, uint64_t headSize,
                                uint64_t qStride, uint64_t kStride, bool isNeoxStyle,
                                std::vector<uint64_t> mRope, std::vector<uint64_t> qOutShape,
                                std::vector<uint64_t> cosSinCacheShape, uint64_t dataType,
                                const uint32_t tileCount, RopeWithSinCosCacheTilingData &tilingData);
#endif // ROPE_TILING_H

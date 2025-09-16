#ifndef NORM_AND_ROPE_TILING_DATA_H_
#define NORM_AND_ROPE_TILING_DATA_H_

#include <cstdint>

// namespace TileOps {
struct RmsNormAndRopeAndReshapeAndCacheTilingData {
    void *inData0;
    void *inData1;
    void *inData2;
    void *inData3;
    void *inData4;
    void *inData6;
    void *outData;
    uint32_t numRow;
    uint32_t numCol;
    uint32_t numCore;
    float avgFactor;
    uint32_t precisionMode;
    float epsilon;
    uint32_t ropeNumTokens;
    uint32_t ropeHiddenSizeK;
    uint32_t ropeHeadDimK;
    uint32_t ropeHeadNumK;
    uint32_t racNumTokens;
    uint32_t slotMappingLen;
    uint32_t racNumHeads;
    uint32_t racHeadSizeK;
    uint32_t rotaryCoeff;
    uint32_t maxRow;
};
// }
#endif // NORM_AND_ROPE_TILING_DATA_H_
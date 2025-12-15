#include <iostream>
#include <cstdio>
#include "reshape_and_cache_tiling_data.h"
#include "reshape_and_cache_tiling.h"
#include "common_tiling_data.h"

#include "fp16_t.h"
using fp16_t = op::fp16_t;

namespace {
    constexpr uint32_t TILING_ID_DTYPE = 100000000;
    constexpr uint32_t TILING_ID_MLA = 1000000;
    constexpr uint32_t TILING_ID_MLA_FULL = 2000000;
    constexpr size_t DIM_0 = 0;
    constexpr size_t DIM_1 = 1;
    constexpr size_t DIM_2 = 2;

    constexpr uint32_t ALIGN = 32;
    constexpr uint32_t SMALL_SHAPE = 1000;
}

void PrintTiling(const ReshapeAndCacheTilingData tilingData)
{
    std::cout << " ReshapeAndCacheTilingND keyIn addr " << tilingData.keyIn << "\n"
              << " ReshapeAndCacheTilingND valueIn addr " << tilingData.valueIn << "\n"
              << " ReshapeAndCacheTilingND keyCacheIn addr " << tilingData.keyCacheIn << "\n"
              << " ReshapeAndCacheTilingND valueCacheIn addr " << tilingData.valueCacheIn << "\n"
              << " ReshapeAndCacheTilingND slotMapping addr " << tilingData.slotMapping << "\n"
              << " ReshapeAndCacheTilingND keyCacheOut addr " << tilingData.keyCacheOut << "\n"
              << " ReshapeAndCacheTilingND valueCacheOut addr " << tilingData.valueCacheOut << "\n"
              << "ReshapeAndCacheTilingND tilingData.numTokens " << tilingData.numTokens << "\n"
              << "ReshapeAndCacheTilingND tilingData.numHeads " << tilingData.numHeads << "\n"
              << "ReshapeAndCacheTilingND tilingData.headSizeK " << tilingData.headSizeK << "\n"
              << "ReshapeAndCacheTilingND tilingData.headSizeV " <<tilingData.headSizeV << "\n"
              << "ReshapeAndCacheTilingND tilingData.typeByte " <<tilingData.typeByte << "\n"
              << "ReshapeAndCacheTilingND tilingData.tilingKey " <<tilingData.tilingKey << "\n"
              << "ReshapeAndCacheTilingND tilingData.offsetK " <<tilingData.offsetK << "\n"
              << "ReshapeAndCacheTilingND tilingData.offsetV " <<tilingData.offsetV << "\n"
              << "ReshapeAndCacheTilingND tilingData.strideK " <<tilingData.strideK << "\n"
              << "ReshapeAndCacheTilingND tilingData.strideV " <<tilingData.strideV << "\n"
              << std::endl;
}

uint32_t ReshapeAndCacheTilingND(void *keyIn, void *valueIn, void *keyCacheIn, void *valueCacheIn, void *slotMapping,
                            void *keyCacheOut, void *valueCacheOut, 
                            std::vector<uint64_t> kShape, std::vector<uint64_t> vShape, uint64_t dataType,
                            uint32_t &tileCount, ReshapeAndCacheTilingData &tilingData,
                            uint32_t offsetK, uint32_t offsetV, uint32_t strideK, uint32_t strideV)
{
    uint32_t numTokens = static_cast<uint32_t>(kShape.at(DIM_0));
    uint32_t numHeads = static_cast<uint32_t>(kShape.at(DIM_1));
    uint32_t headSizeK = static_cast<uint32_t>(kShape.at(DIM_2));
    
    // MKI_CHECK(numTokens > 0 && numTokens <= INT_MAX, "numTokens is invalid", return false);
    // MKI_CHECK(numHeads > 0 && numHeads <= INT_MAX, "numHeads is invalid", return false);
    // MKI_CHECK(headSizeK > 0 && headSizeK <= INT_MAX, "headSizeK is invalid", return false);
    tilingData.numTokens = numTokens;
    tilingData.numHeads = numHeads;
    tilingData.headSizeK = headSizeK;
    switch (dataType) {
        case TENSOR_DTYPE_FLOAT16:
            tilingData.typeByte = static_cast<uint32_t>(sizeof(fp16_t));
            break;
        case TENSOR_DTYPE_BF16:
            tilingData.typeByte = static_cast<uint32_t>(sizeof(fp16_t));
            break;
        case TENSOR_DTYPE_INT8:
            tilingData.typeByte = static_cast<uint32_t>(sizeof(int8_t));
            break;
    }

    uint32_t tilingKey = 0;
    uint32_t headSizeV = static_cast<uint32_t>(vShape.at(DIM_2));
    // auto &key = launchParam.GetInTensor(DIM_0);
    // auto &value = launchParam.GetInTensor(DIM_1);
    // auto &vShape = launchParam.GetInTensor(DIM_1).desc.dims;
    // MKI_CHECK(headSizeV > 0 && headSizeV <= INT_MAX, "headSizeV is invalid",
    //     return Status::FailStatus(ERROR_INVALID_VALUE));
    // if (!key.desc.IsContiguous()) {
    //     ReshapeAndCacheNctTilingData *tilingDataPtr =
    //         reinterpret_cast<AtbOps::ReshapeAndCacheNctTilingData *>(kernelInfo.GetTilingHostAddr());
    //     auto &offsetK = key.desc.offset;
    //     auto &offsetV = value.desc.offset;

    //     tilingDataPtr->headSizeV = static_cast<uint32_t>(headSizeV);
    //     tilingDataPtr->offsetK = static_cast<int64_t>(offsetK);
    //     tilingDataPtr->offsetV = static_cast<int64_t>(offsetV);
    //     for (uint32_t i = 0; i < SHAPE_DIMS; ++i) {
    //         tilingDataPtr->stride[i] = static_cast<int64_t>(key.desc.strides[i]);
    //     }
    //     blockDim = tilingDataPtr->numTokens < blockDim ? tilingDataPtr->numTokens : blockDim;
    //     bool isAlign = ((tilingDataPtr->numHeads * tilingDataPtr->headSizeK * tilingDataPtr->typeByte) % ALIGN == 0
    //         && (tilingDataPtr->numHeads * tilingDataPtr->headSizeV * tilingDataPtr->typeByte) % ALIGN == 0);
    //     if (tilingDataPtr->numTokens < SMALL_SHAPE && isAlign) {
    //         if (tilingDataPtr->headSizeK == headSizeV) {
    //             tilingKey = TILING_ID_DTYPE * tilingDataPtr->typeByte
    //                         + TILING_ID_MODE * static_cast<uint32_t>(OpParam::ReshapeAndCache::RESHAPE_AND_CACHE_ND)
    //                         + TILING_ID_NCT;
    //         } else {
    //             tilingKey = TILING_ID_DTYPE * tilingDataPtr->typeByte
    //                         + TILING_ID_MODE * static_cast<uint32_t>(OpParam::ReshapeAndCache::RESHAPE_AND_CACHE_ND)
    //                         + TILING_ID_MLA + TILING_ID_NCT;
    //         }
    //     } else {
    //         tilingKey = TILING_ID_DTYPE * tilingDataPtr->typeByte
    //                     + TILING_ID_MODE * static_cast<uint32_t>(OpParam::ReshapeAndCache::RESHAPE_AND_CACHE_ND)
    //                     + TILING_ID_MLA_FULL + TILING_ID_NCT;
    //     }
        
    //     MKI_LOG(INFO) << "numTokens: " << tilingDataPtr->numTokens << ", numHeads: " << tilingDataPtr->numHeads <<
    //         ", headSizeK: " << tilingDataPtr->headSizeK << ", headSizeV: " << headSizeV <<
    //         ", typeByte: " << tilingDataPtr->typeByte << ", offsetK: " << tilingDataPtr->offsetK <<
    //         ", offsetV: " << tilingDataPtr->offsetV <<", tilingKey: " << tilingKey;
    // } else {

    tilingData.headSizeV = static_cast<uint32_t>(headSizeV);
    tileCount = tilingData.numTokens < tileCount ? tilingData.numTokens : tileCount;
    bool isAlign = ((tilingData.numHeads * tilingData.headSizeK * tilingData.typeByte) % ALIGN == 0
        && (tilingData.numHeads * tilingData.headSizeV * tilingData.typeByte) % ALIGN == 0);
    if (tilingData.numTokens < SMALL_SHAPE && isAlign) {
        if (tilingData.headSizeK == headSizeV) {
            tilingKey = TILING_ID_DTYPE * tilingData.typeByte;
        } else {
            tilingKey = TILING_ID_DTYPE * tilingData.typeByte + TILING_ID_MLA;
        }
    } else {
        tilingKey = TILING_ID_DTYPE * tilingData.typeByte + TILING_ID_MLA_FULL;
    }

    // }

    tilingData.tilingKey = tilingKey;
    tilingData.keyIn = keyIn;
    tilingData.valueIn = valueIn;
    tilingData.keyCacheIn = keyCacheIn;
    tilingData.valueCacheIn = valueCacheIn;
    tilingData.slotMapping = slotMapping;
    tilingData.keyCacheOut = keyCacheOut;
    tilingData.valueCacheOut = valueCacheOut;
    tilingData.offsetK = offsetK;
    tilingData.offsetV = offsetV;
    tilingData.strideK = strideK;
    tilingData.strideV = strideV;

//    PrintTiling(tilingData);
    return 0;
}

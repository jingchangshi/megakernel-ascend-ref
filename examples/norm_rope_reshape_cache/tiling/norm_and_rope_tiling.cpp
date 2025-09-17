/*
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/
#include <climits>
#include <iostream>
// #include "mki/utils/platform/platform_info.h"
#include "norm_and_rope_tiling_data.h"
#include "norm_and_rope_tiling.h"
 
namespace {
constexpr uint32_t INPUT_X_IDX = 0;
constexpr uint32_t INPUT_KEYROPE_IDX = 2;
constexpr uint32_t INPUT_COS_IDX = 3;
constexpr uint32_t INPUT_KEYRAC_IDX = 5;
constexpr uint32_t INPUT_SLOTMAPPINF_IDX = 6;
constexpr uint32_t DIM_0 = 0;
constexpr uint32_t DIM_1 = 1;
constexpr uint32_t DIM_2 = 2;
constexpr uint32_t ATTR_0 = 0;
constexpr uint32_t ATTR_1 = 1;
constexpr uint32_t ATTR_2 = 2;
constexpr uint32_t ATTR_3 = 3;
static constexpr uint32_t TILING_FP16 = 101;
static constexpr uint32_t TILING_BF16 = 102;
constexpr uint32_t FP16DATASIZE = 2;
constexpr uint32_t FP32DATASIZE = 4;
 
constexpr uint32_t NUMHEAD = 1;
 
template <typename T>
T CeilDiv(T x, T y)
{
    return y == 0 ? x : (x + y - 1) / y;
}
} // namespace
 
// namespace TileOps {
 
uint32_t RmsNormAndRopeAndReshapeAndCacheTiling(void *inData0, void *inData1, void *inData2, void *inData3, void *inData4,
                                            void *inData6, void *outData, 
                                            std::vector<int64_t> xShape, std::vector<int64_t> keyRopeShape, 
                                            std::vector<int64_t> cosShape, std::vector<int64_t> slotMappingShape, 
                                            const uint32_t tileCount, RmsNormAndRopeAndReshapeAndCacheTilingData &tilingData)
{
    // RmsNormAndRopeAndReshapeAndCacheTilingData *tilingDataPtr =
    //     reinterpret_cast<AtbOps::RmsNormAndRopeAndReshapeAndCacheTilingData *>(kernelInfo.GetTilingHostAddr());
    // MKI_CHECK(tilingDataPtr != nullptr, "tilingHost should not be empty",
    //     return Status::FailStatus(ERROR_INVALID_VALUE, "tilingHost should not be empty"));
    // auto ret = TilingKeyChose(launchParam, kernelInfo, tilingDataPtr);
    // if (!ret.Ok()) {
    //     return Status::FailStatus(ERROR_INVALID_VALUE);
    // }
    // const Mki::SVector<int64_t> &xShape = launchParam.GetInTensor(INPUT_X_IDX).desc.dims;
    tilingData.numRow = 1;
    for (size_t i = 0; i < xShape.size() - 1; ++i) {
        tilingData.numRow *= static_cast<uint32_t>(xShape[i]);
    }
    tilingData.numCol = static_cast<uint32_t>(xShape[xShape.size() - 1]);
    tilingData.avgFactor = static_cast<float>(1.0 / tilingData.numCol);
 
    // const auto coreNum = static_cast<uint32_t>(PlatformInfo::Instance().GetCoreNum(CoreType::CORE_TYPE_VECTOR));
    const auto coreNum = tileCount;
    tilingData.numCore = CeilDiv(tilingData.numRow, CeilDiv(tilingData.numRow, coreNum));
 
    // const auto param = AnyCast<OpParam::RmsNormAndRopeAndReshapeAndCache>(launchParam.GetParam());
    tilingData.epsilon = 1e-5f;
    tilingData.precisionMode = 0;
    tilingData.rotaryCoeff = 2;
    
    // const Mki::SVector<int64_t> &keyRopeShape = launchParam.GetInTensor(INPUT_KEYROPE_IDX).desc.dims;
    // const Mki::SVector<int64_t> &cosShape = launchParam.GetInTensor(INPUT_COS_IDX).desc.dims;
    // const Mki::SVector<int64_t> &slotMappingShape = launchParam.GetInTensor(INPUT_SLOTMAPPINF_IDX).desc.dims;

    tilingData.ropeNumTokens = static_cast<uint32_t>(keyRopeShape.at(DIM_0));
    tilingData.ropeHiddenSizeK = static_cast<uint32_t>(keyRopeShape.at(DIM_1));
    tilingData.ropeHeadDimK = static_cast<uint32_t>(cosShape.at(DIM_1));
    // MKI_CHECK(tilingDataPtr.ropeHeadDimK > 0, "ropeHeadDimK <= 0, which is invalid",
    //           return Status::FailStatus(ERROR_INVALID_VALUE));
    tilingData.ropeHeadNumK = tilingData.ropeHiddenSizeK / tilingData.ropeHeadDimK;
    tilingData.racNumTokens = cosShape.at(DIM_0);
    tilingData.racNumHeads = NUMHEAD;
    tilingData.racHeadSizeK = tilingData.ropeHiddenSizeK + static_cast<uint32_t>(xShape.at(DIM_2));
    tilingData.slotMappingLen = slotMappingShape.at(DIM_0);

    // auto maxUbSize = static_cast<uint32_t>(Mki::PlatformInfo::Instance().GetUbSize());
    uint32_t maxUbSize = 192 * 1024;
    uint32_t allSize = tilingData.numCol * (3 * FP16DATASIZE + 5 * FP32DATASIZE) +
        tilingData.racHeadSizeK * FP16DATASIZE;
    uint32_t maxNPerLoopForUb = maxUbSize / allSize;  // ub每次能载入最大行数（包括所有计算数据）
    // MKI_CHECK(maxNPerLoopForUb > 0, "The input vector is too large. It is not supported currently.",
    //           return Status::FailStatus(ERROR_INVALID_VALUE));
    tilingData.maxRow = maxNPerLoopForUb;
 
    // kernelInfo.SetBlockDim(tilingDataPtr.numCore);

    tilingData.inData0 = inData0;
    tilingData.inData1 = inData1;
    tilingData.inData2 = inData2;
    tilingData.inData3 = inData3;
    tilingData.inData4 = inData4;
    tilingData.inData6 = inData6;
    tilingData.outData = outData;

    std::cout << " in addr " << tilingData.inData0 << "\n"
              << " out addr " << tilingData.outData << "\n"
              << "tilingData.numRow " << tilingData.numRow << "\n"
              << "tilingData.numCol " << tilingData.numCol << "\n"
              << "tilingData.numCore " <<tilingData.numCore << "\n"
              << "tilingData.avgFactor " <<tilingData.avgFactor << "\n"
              << "tilingData.precisionMode " <<tilingData.precisionMode << "\n"
              << "tilingData.epsilon " <<tilingData.epsilon << "\n"
              << "tilingData.ropeNumTokens " <<tilingData.ropeNumTokens << "\n"
              << "tilingData.ropeHiddenSizeK " <<tilingData.ropeHiddenSizeK << "\n"
              << "tilingData.ropeHeadDimK " <<tilingData.ropeHeadDimK << "\n"
              << "tilingData.ropeHeadNumK " <<tilingData.ropeHeadNumK << "\n"
              << "tilingData.racNumTokens " <<tilingData.racNumTokens << "\n"
              << "tilingData.slotMappingLen " <<tilingData.slotMappingLen << "\n"
              << "tilingData.racNumHeads " <<tilingData.racNumHeads << "\n"
              << "tilingData.racHeadSizeK " <<tilingData.racHeadSizeK << "\n"
              << "tilingData.rotaryCoeff " <<tilingData.rotaryCoeff << "\n"
              << "tilingData.maxRow " <<tilingData.maxRow << "\n"
              << std::endl;

    return 0;
}
// } // namespace TileOps
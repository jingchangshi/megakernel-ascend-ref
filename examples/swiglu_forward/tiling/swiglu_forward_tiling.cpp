/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "swiglu_forward_tiling.h"
#include "swiglu_forward_backward_common_tiling.h"
#include "tiling_data.h"

namespace TileOps {
uint32_t SwiGluForwardTiling(std::vector<int64_t> inShape, void *inData, void *outData, void *groupList, const uint32_t dataType,
                           SwiGluForwardTilingData &tilingData, const uint32_t tileCount, const uint32_t dim)
{
//    MKI_LOG(INFO) << "----- [ Enter SwiGluForwardTiling ] -----";
    uint32_t totalCore = tileCount;
    //uint32_t ubSize = PlatformInfo::Instance().GetUbSize();  // A2: 192K
    uint32_t ubSize = 192 * 1024;
//    MKI_LOG(INFO) << "----- ubSize -----" << ubSize;
    if (totalCore >= MAX_CORE_NUMBER || ubSize <= UB_RESERVED_BUFF) {
//        return Status::FailStatus(ERROR_INVALID_VALUE, "Compile Info is invalid, coreNum: " +
//            std::to_string(totalCore) + ", ubSize: " + std::to_string(ubSize));
        return 1;
    }

//    SwiGluForwardTilingData *tilingData = reinterpret_cast<SwiGluForwardTilingData *>(kernelInfo.GetTilingHostAddr());
//    MKI_CHECK(tilingData != nullptr, "tilingData should not be empty",
//                 return Status::FailStatus(ERROR_INVALID_VALUE)); n

//    const SVector<int64_t> &inShape = launchParam.GetInTensor(0).desc.dims;
//    MKI_CHECK(!inShape.empty(), "xshape should not be empty",
//                 return Status::FailStatus(ERROR_INVALID_VALUE, "xshape should not be empty"));
//    auto param = AnyCast<OpParam::Activation>(launchParam.GetParam());
    int32_t inDim = dim;
    if (inDim < 0) {
        inDim += static_cast<int32_t>(inShape.size());
    }

    // 將shape轉化為二維
    // 仅仅需要这个函数计算得到rowLen和colLen
    if (!SetTotalShape<SwiGluForwardTilingData *>(inShape, inDim, &tilingData)) {
        return 1;
    }

    // 计算每核处理的数据情况
    // 无法使用静态的方法计算每个Tile包含多少行
    // 设计新的计算逻辑迁移至Kernel计算内部
    // tilingData.rowLenPerTile = null;
    // 多少列由用户直接写死
    tilingData.colLenPerTile = tilingData.colLen;
    tilingData.tileNumPerLine = CeilDiv(tilingData.colLen, tilingData.colLenPerTile);
    // uint64_t dataNumPerCore = CalDataPerCore<SwiGluForwardTilingData *>(totalCore, dataType, &tilingData);

    // 处理每核内的循环情况
    bool isGrad = false; // 正向
    // 仅仅需要由这个函数计算得到basicDataPerLine和basicDataPerRow
    // 针对basicRowLen按照UB的大小进行计算，而非rowLenPerTile和UB大小的最小值
    bool isSuccess = CalDataPerLoop<SwiGluForwardTilingData *>(ubSize, dataType, &tilingData, isGrad);
    if (!isSuccess) {
        return 1;
//        return Status::FailStatus(ERROR_INVALID_VALUE, "input error");
    }
//    kernelInfo.SetTilingId(dataType);
//    return Status::OkStatus();
    tilingData.inData = inData;
    tilingData.outData = outData;
    tilingData.groupList = groupList;
    tilingData.dataType = dataType;
    return 0;
}
} // namespace TileOps
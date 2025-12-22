/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "tiling_data.h"
#include "gather_v2_tiling.h"
#include <iostream>

namespace TileOps {
const static int64_t BUFFER_NUM = 2;
const static int64_t INDICES_SIZE = 8192;

uint32_t GatherV2Tiling(
    std::vector<int64_t> inShape,
    void *inData, 
    void *indices, 
    void *axis, 
    void *outData, 
    void *workspace, 
    const uint32_t dataType,
    GatherV2TilingData &tilingData, 
    const uint32_t tileCount, const uint32_t dim)
{
//    MKI_LOG(INFO) << "----- [ Enter GatherV2Tiling ] -----";
    uint32_t totalCore = tileCount;  // batch_size * seq_len = 32
    //uint32_t ubSize = PlatformInfo::Instance().GetUbSize();  // A2: 192K
    uint32_t ubSize = 192 * 1024;
//    MKI_LOG(INFO) << "----- ubSize -----" << ubSize;
    if (totalCore >= 128 || ubSize <= 0) {
//        return Status::FailStatus(ERROR_INVALID_VALUE, "Compile Info is invalid, coreNum: " +
//            std::to_string(totalCore) + ", ubSize: " + std::to_string(ubSize));
        return 1;
    }
    // X [vocabe_size, hidden_state]
    // indices [batch_size, indices_num]

    
    int64_t batchSize = inShape[0];  // 1
    int64_t innerSize = inShape[1]; // hiddenSize // 2048
    int64_t gatherDimSize = inShape[2]; //vocabSize 151936
    int64_t indicesSize = inShape[3]; // batch_size * seq_len = 1 * 1 = 1
    int64_t outerSize = 1;

    int64_t gatherSize = indicesSize / batchSize; //1 / 1 = 1

    int64_t blockFactor = batchSize * outerSize * gatherSize / totalCore; // 1 * 1 * 1 / 2 = 0
    int64_t tailBlockFactor = batchSize * outerSize * gatherSize - blockFactor * totalCore; // 1 * 1 * 1 - 1 * 0 = 1
    int64_t ySize = batchSize * outerSize * gatherSize * innerSize; // 1 * 1 * 32 * 512 = 16384
    printf("blockFactor: %ld,  tailBlockFactor: %ld \n", blockFactor, tailBlockFactor);
    // TODO   32/sizeof(dataType)
    int64_t ubBlockSize = 32;
    // TODO improveDtypeSize_ = sizeof(dataType)
    int64_t improveDtypeSize = 4;
    int64_t ubAviable = (ubSize - INDICES_SIZE) / ubBlockSize * ubBlockSize / improveDtypeSize / BUFFER_NUM;
    std::cout << "OpRunnerGatherV2 (ubSize - INDICES_SIZE) / ubBlockSize " << (ubSize - INDICES_SIZE) / ubBlockSize <<std::endl;
    std::cout << "OpRunnerGatherV2 (ubSize - INDICES_SIZE) / ubBlockSize " << (ubSize - INDICES_SIZE) / ubBlockSize * ubBlockSize / improveDtypeSize <<std::endl;
    std::cout << "OpRunnerGatherV2 ubAviable " << ubAviable <<std::endl;
    int64_t needCoreNum = tailBlockFactor;

    tilingData.inData = inData;
    tilingData.indices = indices;
    tilingData.axis = axis;
    tilingData.outData = outData;
    tilingData.needCoreNum = needCoreNum;
    tilingData.batchSize = batchSize;
    tilingData.outerSize = outerSize;
    tilingData.gatherDimSize = gatherDimSize;
    tilingData.gatherSize = gatherSize;
    tilingData.innerSize = innerSize;
    tilingData.xSize = 0;
    tilingData.indicesSize = indicesSize;
    tilingData.ySize = ySize;
    tilingData.negativeIndexSupport = false;
    tilingData.perCoreElements = blockFactor;
    tilingData.lastCoreElements = tailBlockFactor;
    tilingData.maxElement = ubAviable; // 23Kb
    tilingData.indiceUbSize = INDICES_SIZE;
    tilingData.dtypeSize = 4;
    tilingData.supportOutOfBoundIndex = 0;

    std::cout << "OpRunnerGatherV2 tilingData.inData " << tilingData.inData <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.indices " << tilingData.indices <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.outData " << tilingData.outData <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.axis " << tilingData.axis <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.needCoreNum " << tilingData.needCoreNum <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.batchSize " << tilingData.batchSize <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.outerSize " << tilingData.outerSize <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.gatherDimSize " << tilingData.gatherDimSize <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.gatherSize " << tilingData.gatherSize <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.innerSize " << tilingData.innerSize <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.indicesSize " << tilingData.indicesSize <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.perCoreElements " << tilingData.perCoreElements <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.lastCoreElements " << tilingData.lastCoreElements <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.maxElement " << tilingData.maxElement <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.indiceUbSize " << tilingData.indiceUbSize <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.dtypeSize " << tilingData.dtypeSize <<std::endl;
    std::cout << "OpRunnerGatherV2 tilingData.supportOutOfBoundIndex " << tilingData.supportOutOfBoundIndex <<std::endl;

    return 0;
}

} // namespace TileOps
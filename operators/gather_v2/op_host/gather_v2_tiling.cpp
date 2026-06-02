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
#include "ge_error_codes.h"

namespace TileOps {
const static int64_t BUFFER_NUM = 2;
const static int64_t INDICES_SIZE = 8192;
enum GatherDimIndex {
    GATHER_BATCH_SIZE = 0,
    GATHER_INNER_SIZE = 1,
    GATHER_DIM_SIZE = 2,
    GATHER_INDICES_SIZE = 3,
    GATHER_INPUT_OUTPUT_SIZE = 4
};
ge::graphStatus GatherV2Tiling(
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
    uint32_t totalCore = tileCount;  // batch_size * seq_len = 32
    uint32_t ubSize = 192 * 1024;
    if (totalCore >= 128 || ubSize <= 0) {
        return ge::GRAPH_FAILED;
    }
    // X [vocabe_size, hidden_state]
    // indices [batch_size, indices_num]

    if (inShape.size() < GATHER_INPUT_OUTPUT_SIZE) { 
        return ge::GRAPH_FAILED; 
    }
    int64_t batchSize = inShape[GATHER_BATCH_SIZE];  
    int64_t innerSize = inShape[GATHER_INNER_SIZE]; // hiddenSize // 2048
    int64_t gatherDimSize = inShape[GATHER_INDICES_SIZE]; //vocabSize 151936
    int64_t indicesSize = inShape[GATHER_INDICES_SIZE]; 
    int64_t outerSize = 1;

    int64_t gatherSize = indicesSize / batchSize; 

    int64_t blockFactor = batchSize * outerSize * gatherSize / totalCore; 
    if (blockFactor == 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t tailBlockFactor = batchSize * outerSize * gatherSize - blockFactor * totalCore; 
    int64_t ySize = batchSize * outerSize * gatherSize * innerSize; 
    int64_t ubBlockSize = 32;
    
    int64_t improveDtypeSize = 4;
    int64_t ubAviable = (ubSize - INDICES_SIZE) / ubBlockSize * ubBlockSize / improveDtypeSize / BUFFER_NUM;
    int64_t needCoreNum = tailBlockFactor;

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

    return ge::GRAPH_SUCCESS;;
}

} // namespace TileOps
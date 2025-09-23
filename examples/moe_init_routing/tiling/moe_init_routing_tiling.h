/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ASCEND_OP_MOE_INIT_ROUTING_TILING_H
#define ASCEND_OP_MOE_INIT_ROUTING_TILING_H

#include <iostream>
#include <vector>

namespace TileOps {
constexpr int64_t NUM_TWO = 2;
constexpr int64_t NUM_THREE = 3;
constexpr int64_t SORT32_ALIGN_ELEMENT = 32;

#pragma pack(1)
struct GatherOutComputeTilingData {
    int64_t needCoreNum = 0;
    int64_t activateRows = 0;
    int64_t perCoreRows = 0;
    int64_t perCoreK = 0;
    int64_t perCorePerLoopK = 0;
    int64_t perCoreLastLoopK = 0;
    int64_t perCorePerLoopRows = 0;
    int64_t perCoreLastLoopRows = 0;
    int64_t lastCoreRows = 0;
    int64_t lastCoreK = 0;
    int64_t lastCorePerLoopK = 0;
    int64_t lastCoreLastLoopK = 0;
    int64_t lastCorePerLoopRows = 0;
    int64_t lastCoreLastLoopRows = 0;
    int64_t maxColsOneLoop = 0;
    int64_t splitFlag = 0;
};
#pragma pack()

#pragma pack(1)
struct SortOutComputeTilingData {
    int64_t oneLoopMaxElements = 0;
};
#pragma pack()

#pragma pack(1)
struct VMSMiddleComputeTilingData {
    int64_t needCoreNum = 0;
};
#pragma pack()

#pragma pack(1)
struct VBSComputeTilingData {
    int64_t needCoreNum = 0;
    int64_t perCoreElements = 0;
    int64_t perCoreLoops = 0;
    int64_t perCorePerLoopElements = 0;
    int64_t perCoreLastLoopElements = 0;
    int64_t lastCoreElements = 0;
    int64_t lastCoreLoops = 0;
    int64_t lastCorePerLoopElements = 0;
    int64_t lastCoreLastLoopElements = 0;
    int64_t oneLoopMaxElements = 0;
};
#pragma pack()

#pragma pack(1)
struct MoeInitRoutingTilingData {
    int64_t coreNum = 0;
    int64_t n = 0;
    int64_t cols = 0;
    int64_t k = 0;
    VBSComputeTilingData vbsComputeParamsOp;
    VMSMiddleComputeTilingData vmsMiddleComputeParamsOp;
    SortOutComputeTilingData sortOutComputeParamsOp;
    GatherOutComputeTilingData srcToDstComputeParamsOp;
    GatherOutComputeTilingData gatherOutComputeParamsOp;
};
#pragma pack()

#define DTYPE_X float

const std::vector<uint32_t> assist = {
    0,  0, 0, 0, 0, 0, 0, 0, 1,  0, 0, 0, 0, 0, 0, 0, 2,  0, 0, 0, 0, 0, 0, 0, 3,  0, 0, 0, 0, 0, 0, 0,
    4,  0, 0, 0, 0, 0, 0, 0, 5,  0, 0, 0, 0, 0, 0, 0, 6,  0, 0, 0, 0, 0, 0, 0, 7,  0, 0, 0, 0, 0, 0, 0,
    8,  0, 0, 0, 0, 0, 0, 0, 9,  0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 11, 0, 0, 0, 0, 0, 0, 0,
    12, 0, 0, 0, 0, 0, 0, 0, 13, 0, 0, 0, 0, 0, 0, 0, 14, 0, 0, 0, 0, 0, 0, 0, 15, 0, 0, 0, 0, 0, 0, 0,
    16, 0, 0, 0, 0, 0, 0, 0, 17, 0, 0, 0, 0, 0, 0, 0, 18, 0, 0, 0, 0, 0, 0, 0, 19, 0, 0, 0, 0, 0, 0, 0,
    20, 0, 0, 0, 0, 0, 0, 0, 21, 0, 0, 0, 0, 0, 0, 0, 22, 0, 0, 0, 0, 0, 0, 0, 23, 0, 0, 0, 0, 0, 0, 0,
    24, 0, 0, 0, 0, 0, 0, 0, 25, 0, 0, 0, 0, 0, 0, 0, 26, 0, 0, 0, 0, 0, 0, 0, 27, 0, 0, 0, 0, 0, 0, 0,
    28, 0, 0, 0, 0, 0, 0, 0, 29, 0, 0, 0, 0, 0, 0, 0, 30, 0, 0, 0, 0, 0, 0, 0, 31, 0, 0, 0, 0, 0, 0, 0
};

void print_tiling(const MoeInitRoutingTilingData *tilingPrint)
{
    std::cout << "coreNum " << tilingPrint->coreNum << std::endl;
    std::cout << "n " <<  tilingPrint->n << std::endl;
    std::cout << "k " << tilingPrint->k << std::endl;
    std::cout << "cols " << tilingPrint->cols << std::endl;

    // VBSComputeTilingData
    std::cout << "bsComputeParamsOp.needCoreNum " << tilingPrint->vbsComputeParamsOp.needCoreNum << std::endl;
    std::cout << "bsComputeParamsOp.perCoreElements " << tilingPrint->vbsComputeParamsOp.perCoreElements << std::endl;
    std::cout << "bsComputeParamsOp.perCoreLoops " << tilingPrint->vbsComputeParamsOp.perCoreLoops << std::endl;
    std::cout << "bsComputeParamsOp.perCorePerLoopElements " << tilingPrint->vbsComputeParamsOp.perCorePerLoopElements << std::endl;
    std::cout << "bsComputeParamsOp.perCoreLastLoopElements " << tilingPrint->vbsComputeParamsOp.perCoreLastLoopElements << std::endl;
    std::cout << "bsComputeParamsOp.lastCoreElements " << tilingPrint->vbsComputeParamsOp.lastCoreElements << std::endl;
    std::cout << "bsComputeParamsOp.lastCoreLoops " << tilingPrint->vbsComputeParamsOp.lastCoreLoops << std::endl;
    std::cout << "bsComputeParamsOp.lastCorePerLoopElements " << tilingPrint->vbsComputeParamsOp.lastCorePerLoopElements << std::endl;
    std::cout << "bsComputeParamsOp.lastCoreLastLoopElements " << tilingPrint->vbsComputeParamsOp.lastCoreLastLoopElements << std::endl;
    std::cout << "bsComputeParamsOp.oneLoopMaxElements " << tilingPrint->vbsComputeParamsOp.oneLoopMaxElements << std::endl;
    
    // VMSMiddleComputeTilingData
    std::cout << "vmsMiddleComputeParamsOp.needCoreNum " << tilingPrint->vmsMiddleComputeParamsOp.needCoreNum << std::endl;
    
    // SortOutComputeTilingData
    std::cout << "sortOutComputeParamsOp.oneLoopMaxElements " << tilingPrint->sortOutComputeParamsOp.oneLoopMaxElements << std::endl;
    
    // srcToDstComputeParamsOp
    std::cout << "srcToDstComputeParamsOp.needCoreNum " << tilingPrint->srcToDstComputeParamsOp.needCoreNum << std::endl;
    std::cout << "srcToDstComputeParamsOp.activateRows " << tilingPrint->srcToDstComputeParamsOp.activateRows << std::endl;
    std::cout << "srcToDstComputeParamsOp.perCoreRows " << tilingPrint->srcToDstComputeParamsOp.perCoreRows << std::endl;
    std::cout << "srcToDstComputeParamsOp.perCoreK " << tilingPrint->srcToDstComputeParamsOp.perCoreK << std::endl;
    std::cout << "srcToDstComputeParamsOp.perCorePerLoopK " << tilingPrint->srcToDstComputeParamsOp.perCorePerLoopK << std::endl;
    std::cout << "srcToDstComputeParamsOp.perCoreLastLoopK " << tilingPrint->srcToDstComputeParamsOp.perCoreLastLoopK << std::endl;
    std::cout << "srcToDstComputeParamsOp.perCorePerLoopRows " << tilingPrint->srcToDstComputeParamsOp.perCorePerLoopRows << std::endl;
    std::cout << "srcToDstComputeParamsOp.perCoreLastLoopRows " << tilingPrint->srcToDstComputeParamsOp.perCoreLastLoopRows << std::endl;
    std::cout << "srcToDstComputeParamsOp.lastCoreRows " << tilingPrint->srcToDstComputeParamsOp.lastCoreRows << std::endl;
    std::cout << "srcToDstComputeParamsOp.lastCoreK " << tilingPrint->srcToDstComputeParamsOp.lastCoreK << std::endl;
    std::cout << "srcToDstComputeParamsOp.lastCorePerLoopK " << tilingPrint->srcToDstComputeParamsOp.lastCorePerLoopK << std::endl;
    std::cout << "srcToDstComputeParamsOp.lastCoreLastLoopK " << tilingPrint->srcToDstComputeParamsOp.lastCoreLastLoopK << std::endl;
    std::cout << "srcToDstComputeParamsOp.lastCorePerLoopRows " << tilingPrint->srcToDstComputeParamsOp.lastCorePerLoopRows << std::endl;
    std::cout << "srcToDstComputeParamsOp.lastCoreLastLoopRows " << tilingPrint->srcToDstComputeParamsOp.lastCoreLastLoopRows << std::endl;
    std::cout << "srcToDstComputeParamsOp.maxColsOneLoop " << tilingPrint->srcToDstComputeParamsOp.maxColsOneLoop << std::endl;
    std::cout << "srcToDstComputeParamsOp.splitFlag " << tilingPrint->srcToDstComputeParamsOp.splitFlag << std::endl;
    
    // gatherOutComputeParamsOp
    std::cout << "gatherOutComputeParamsOp.needCoreNum " << tilingPrint->gatherOutComputeParamsOp.needCoreNum << std::endl;
    std::cout << "gatherOutComputeParamsOp.activateRows " << tilingPrint->gatherOutComputeParamsOp.activateRows << std::endl;
    std::cout << "gatherOutComputeParamsOp.perCoreRows " << tilingPrint->gatherOutComputeParamsOp.perCoreRows << std::endl;
    std::cout << "gatherOutComputeParamsOp.perCoreK " << tilingPrint->gatherOutComputeParamsOp.perCoreK << std::endl;
    std::cout << "gatherOutComputeParamsOp.perCorePerLoopK " << tilingPrint->gatherOutComputeParamsOp.perCorePerLoopK << std::endl;
    std::cout << "gatherOutComputeParamsOp.perCoreLastLoopK " << tilingPrint->gatherOutComputeParamsOp.perCoreLastLoopK << std::endl;
    std::cout << "gatherOutComputeParamsOp.perCorePerLoopRows " << tilingPrint->gatherOutComputeParamsOp.perCorePerLoopRows << std::endl;
    std::cout << "gatherOutComputeParamsOp.perCoreLastLoopRows " << tilingPrint->gatherOutComputeParamsOp.perCoreLastLoopRows << std::endl;
    std::cout << "gatherOutComputeParamsOp.lastCoreRows " << tilingPrint->gatherOutComputeParamsOp.lastCoreRows << std::endl;
    std::cout << "gatherOutComputeParamsOp.lastCoreK " << tilingPrint->gatherOutComputeParamsOp.lastCoreK << std::endl;
    std::cout << "gatherOutComputeParamsOp.lastCorePerLoopK " << tilingPrint->gatherOutComputeParamsOp.lastCorePerLoopK << std::endl;
    std::cout << "gatherOutComputeParamsOp.lastCoreLastLoopK " << tilingPrint->gatherOutComputeParamsOp.lastCoreLastLoopK << std::endl;
    std::cout << "gatherOutComputeParamsOp.lastCorePerLoopRows " << tilingPrint->gatherOutComputeParamsOp.lastCorePerLoopRows << std::endl;
    std::cout << "gatherOutComputeParamsOp.lastCoreLastLoopRows " << tilingPrint->gatherOutComputeParamsOp.lastCoreLastLoopRows << std::endl;
    std::cout << "gatherOutComputeParamsOp.maxColsOneLoop " << tilingPrint->gatherOutComputeParamsOp.maxColsOneLoop << std::endl;
    std::cout << "gatherOutComputeParamsOp.splitFlag " << tilingPrint->gatherOutComputeParamsOp.splitFlag << std::endl;
}

} // namespace TileOps

#endif // ASCEND_OP_MOE_INIT_ROUTING_TILING_H

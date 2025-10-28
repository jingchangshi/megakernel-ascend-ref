/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "../tiling/moe_gating_top_k_softmax_tiling_def.h"
#include "moe_gating_topk_softmax.h"
using namespace AscendC;
using namespace MoeGatingTopKSoftmax;

#define MOE_GATING_TOP_K_SOFTMAX_PERF_IMPL(INPUT_TYPE, COL_RANGE)                                  \
  do {                                                                                             \
    MoeGatingTopKSoftmaxPerf<INPUT_TYPE, COL_RANGE> op;                                    \
    op.Init(inp1, nullptr, out1, out2, out3, i, j, &tiling);              \
    op.Process(&tiling);                                                                        \
  } while (0)

struct MoeGatingTopKSoftmaxPerfParams {
    GM_ADDR ptrs[4];
    MoeGatingTopKSoftmaxPerfTilingData tilingData;
};
extern "C" __attribute__((noinline)) __aicore__ void moe_gating_topk_softmax_impl(__gm__ uint8_t* args, uint16_t i, uint16_t j)
{
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *A = (__gm__ uint8_t*)(args_ptr[0]);
    __gm__ uint8_t *B = (__gm__ uint8_t*)(args_ptr[1]);
    GM_ADDR input_gm = A;
    GM_ADDR output_gm = B;
    __gm__ MoeGatingTopKSoftmaxPerfParams* params = (__gm__ MoeGatingTopKSoftmaxPerfParams*) args;
    GM_ADDR inp1 = reinterpret_cast<GM_ADDR>(params->ptrs[0]);
    GM_ADDR out1 = reinterpret_cast<GM_ADDR>(params->ptrs[1]);
    GM_ADDR out2 = reinterpret_cast<GM_ADDR>(params->ptrs[2]);
    GM_ADDR out3 = reinterpret_cast<GM_ADDR>(params->ptrs[3]);

    MoeGatingTopKSoftmaxPerfTilingData tiling;
    tiling.tilingKey = params->tilingData.tilingKey;
    tiling.row = params->tilingData.row;
    tiling.col = params->tilingData.col;
    tiling.colBytesAlign = params->tilingData.colBytesAlign;
    tiling.colAlign = params->tilingData.colAlign;
    tiling.k = params->tilingData.k;
    tiling.kAlign = params->tilingData.kAlign;
    tiling.blockNum = params->tilingData.blockNum;
    tiling.blockFormer = params->tilingData.blockFormer;
    tiling.blockTail = params->tilingData.blockTail;
    tiling.ubLoopOfFormerBlock = params->tilingData.ubLoopOfFormerBlock;
    tiling.ubLoopOfTailBlock = params->tilingData.ubLoopOfTailBlock;
    tiling.ubFormer = params->tilingData.ubFormer;
    tiling.ubTailOfFormerBlock = params->tilingData.ubTailOfFormerBlock;
    tiling.ubTailOfTailBlock = params->tilingData.ubTailOfTailBlock;
    tiling.topKValuesMask = params->tilingData.topKValuesMask;
    tiling.topKIndicesMask = params->tilingData.topKIndicesMask;
    tiling.bufferElemSize = params->tilingData.bufferElemSize;

    MOE_GATING_TOP_K_SOFTMAX_PERF_IMPL(bfloat16_t, ColRangeEnum::BIGGER_THAN_64);
}

extern "C" __global__ __aicore__ void moe_gating_topk_softmax(){
    moe_gating_topk_softmax_impl(nullptr, 0, 0);
}
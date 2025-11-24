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
#include "swiglu_forward.h"
using namespace AscendC;

extern "C" __attribute__((noinline)) __aicore__ void swiglu_forward_impl(__gm__ uint8_t* args, uint16_t tileI, uint16_t tileCnt)
{
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t *inData = (__gm__ uint8_t*)(args_ptr[0]);
    __gm__ uint8_t *outData = (__gm__ uint8_t*)(args_ptr[1]);
    __gm__ uint8_t *groupList = (__gm__ uint8_t*)(args_ptr[2]);
    GM_ADDR input_gm = inData;
    GM_ADDR output_gm = outData;
    GM_ADDR groupList_gm = groupList;

    TileOps::SwiGluForwardTilingData tiling;
    __gm__ TileOps::SwiGluForwardTilingData *args_ptr2 = (__gm__ TileOps::SwiGluForwardTilingData*)args;
    tiling.rowLen = args_ptr2->rowLen;
    tiling.colLen = args_ptr2->colLen;
    // tiling.rowLenPerTile = args_ptr2->rowLenPerTile;
    tiling.colLenPerTile = args_ptr2->colLenPerTile;
    tiling.tileNumPerLine = args_ptr2->tileNumPerLine;
    tiling.basicRowLen = args_ptr2->basicRowLen;
    tiling.basicColLen = args_ptr2->basicColLen;
    tiling.dataType = args_ptr2->dataType;

    if (tiling.dataType == TENSOR_DTYPE_FLOAT16) { // 1代表fp16 type
        SwigluForward<half, half> op;
        op.Init(input_gm, output_gm, groupList_gm, tiling);
        op.Process(tileI, tileCnt);
    } else if (tiling.dataType == TENSOR_DTYPE_FLOAT) { // 0代表float type
        SwigluForward<float, float> op;
        op.Init(input_gm, output_gm, groupList_gm, tiling);
        op.Process(tileI, tileCnt);
    } else if (tiling.dataType ==  TENSOR_DTYPE_BF16) {
// #if defined(__CCE_KT_TEST__) || (__CCE_AICORE__ == 220)
        SwigluForward<bfloat16_t, bfloat16_t> op;
        op.Init(input_gm, output_gm, groupList_gm, tiling);
        op.Process(tileI, tileCnt);
// #endif
    }
}

extern "C" __global__ __aicore__ void swiglu_forward(){
    swiglu_forward_impl(nullptr, 0, 0);
}
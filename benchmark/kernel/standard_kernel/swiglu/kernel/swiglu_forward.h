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
#include "swiglu_forward_impl.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void swiglu_forward(__gm__ uint8_t* input_gm,
                                                        __gm__ uint8_t* output_gm,
                                                        TileOps::SwiGluForwardTilingData tiling) {
    
    AsdOps::SwiGluForwardTilingData tiling_data;
    tiling_data.rowLen = tiling.rowLen;
    tiling_data.colLen = tiling.colLen;
    tiling_data.rowLenPerCore = tiling.rowLenPerTile;
    tiling_data.colLenPerCore = tiling.colLenPerTile;
    tiling_data.coreNumPerLine = tiling.tileNumPerLine;
    tiling_data.basicRowLen = tiling.basicRowLen;
    tiling_data.basicColLen = tiling.basicColLen;

    SwigluForward<half, half> op;
    op.Init(input_gm, output_gm, tiling_data);
    op.Process();

}
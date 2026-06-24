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

extern "C" __attribute__((noinline)) __aicore__ void swiglu_forward_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                                                                         uint16_t tileI, uint16_t tileCnt)
{
    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)args;
    __gm__ uint8_t* inData = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t* groupList = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t* outData = (__gm__ uint8_t*)(ios_ptr[2]);
    GM_ADDR input_gm = inData;
    GM_ADDR output_gm = outData;
    GM_ADDR groupList_gm = groupList;

    TileOps::SwiGluForwardTilingData tiling;
    __gm__ uint64_t* args_ptr2 = (__gm__ uint64_t*)args;
    tiling.rowLen = (uint32_t)(args_ptr2[0]);
    tiling.colLen = (uint32_t)(args_ptr2[1]);
    tiling.colLenPerTile = (uint32_t)(args_ptr2[2]);
    tiling.tileNumPerLine = (uint32_t)(args_ptr2[3]);
    tiling.basicRowLen = (uint16_t)(args_ptr2[4]);
    tiling.basicColLen = (uint16_t)(args_ptr2[5]);
    tiling.dataType = (uint16_t)(args_ptr2[6]);
#ifdef DEBUG_ENABLE
    AscendC::printf("[swiglu_forward_impl]tileI:%d tileCnt:%d \n", tileI, tileCnt);
    AscendC::printf("[swiglu_forward_impl]ios_ptr:%llx\n", ios_ptr);
    AscendC::printf("[swiglu_forward_impl]args_ptr:%llx\n", args_ptr);
    AscendC::printf("[swiglu_forward_impl]inData:%llx\n", inData);
    AscendC::printf("[swiglu_forward_impl]groupList:%llx\n", groupList);
    AscendC::printf("[swiglu_forward_impl]outData:%llx\n", outData);

    AscendC::printf("[swiglu_forward_impl]tiling.rowLen:%d\n", tiling.rowLen);
    AscendC::printf("[swiglu_forward_impl]tiling.colLen:%d\n", tiling.colLen);
    AscendC::printf("[swiglu_forward_impl]tiling.colLenPerTile:%d\n", tiling.colLenPerTile);
    AscendC::printf("[swiglu_forward_impl]tiling.tileNumPerLine:%d\n", tiling.tileNumPerLine);
    AscendC::printf("[swiglu_forward_impl]tiling.basicRowLen:%d\n", tiling.basicRowLen);
    AscendC::printf("[swiglu_forward_impl]tiling.basicColLen:%d\n", tiling.basicColLen);
    AscendC::printf("[swiglu_forward_impl]tiling.dataType:%d\n", tiling.dataType);
#endif

    if (tiling.dataType == TileOps::TENSOR_DTYPE_FLOAT16) {
        SwigluForward<half, half> op;
        op.Init(input_gm, output_gm, groupList_gm, tiling);
        op.Process(tileI, tileCnt);
    } else if (tiling.dataType == TileOps::TENSOR_DTYPE_FLOAT) {
        SwigluForward<float, float> op;
        op.Init(input_gm, output_gm, groupList_gm, tiling);
        op.Process(tileI, tileCnt);
    } else if (tiling.dataType == TileOps::TENSOR_DTYPE_BF16) {
        // #if defined(__CCE_KT_TEST__) || (__CCE_AICORE__ == 220)
        SwigluForward<bfloat16_t, bfloat16_t> op;
        op.Init(input_gm, output_gm, groupList_gm, tiling);
        op.Process(tileI, tileCnt);
        // #endif
    }
}

extern "C" __global__ __aicore__ void swiglu_forward()
{
    swiglu_forward_impl(nullptr, nullptr, 0, 0);
}

// ===== MK wrapper kernel =====
// Distributes numGroups (experts) across tCnt AICores.
// Each AICore processes groups [start, end) by calling Process with tileI=groupIdx.
extern "C" __attribute__((noinline)) __aicore__ void swiglu_forward_mk_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args,
                                                                            uint16_t tId, uint16_t tCnt)
{
    __gm__ uint64_t* ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint8_t* inData = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t* groupList = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t* outData = (__gm__ uint8_t*)(ios_ptr[2]);
    GM_ADDR input_gm = inData;
    GM_ADDR output_gm = outData;
    GM_ADDR groupList_gm = groupList;

    // Read args as uint64_t array (matches host-side SwigluForwardOpArgs.fields[])
    __gm__ uint64_t* args_ptr = (__gm__ uint64_t*)args;
    TileOps::SwiGluForwardTilingData tiling;
    tiling.rowLen = (uint32_t)(args_ptr[0]);
    tiling.colLen = (uint32_t)(args_ptr[1]);
    tiling.colLenPerTile = (uint32_t)(args_ptr[2]);
    tiling.tileNumPerLine = (uint32_t)(args_ptr[3]);
    tiling.basicRowLen = (uint16_t)(args_ptr[4]);
    tiling.basicColLen = (uint16_t)(args_ptr[5]);
    tiling.dataType = (uint16_t)(args_ptr[6]);
    uint32_t numGroups = (uint32_t)(args_ptr[7]);

    // Distribute numGroups across tCnt AICores
    uint32_t perCore = (numGroups + tCnt - 1) / tCnt;
    uint32_t start = tId * perCore;
    uint32_t end = start + perCore;
    if (end > numGroups)
        end = numGroups;
#ifdef DEBUG_ENABLE
    AscendC::printf("[swiglu_mk] tId:%d tCnt:%d numGroups:%d range:[%d,%d)\n", tId, tCnt, numGroups, start, end);
#endif
    if (tiling.dataType == TileOps::TENSOR_DTYPE_BF16) {
        SwigluForward<bfloat16_t, bfloat16_t> op;
        op.Init(input_gm, output_gm, groupList_gm, tiling);
        for (uint32_t g = start; g < end; g++) {
            op.Process((uint16_t)g, (uint16_t)numGroups);
        }
    } else if (tiling.dataType == TileOps::TENSOR_DTYPE_FLOAT16) {
        SwigluForward<half, half> op;
        op.Init(input_gm, output_gm, groupList_gm, tiling);
        for (uint32_t g = start; g < end; g++) {
            op.Process((uint16_t)g, (uint16_t)numGroups);
        }
    } else if (tiling.dataType == TileOps::TENSOR_DTYPE_FLOAT) {
        SwigluForward<float, float> op;
        op.Init(input_gm, output_gm, groupList_gm, tiling);
        for (uint32_t g = start; g < end; g++) {
            op.Process((uint16_t)g, (uint16_t)numGroups);
        }
    }
}

extern "C" __global__ __aicore__ void swiglu_forward_mk()
{
    swiglu_forward_mk_impl(nullptr, nullptr, 0, 0);
}
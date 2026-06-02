/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file gather_v2.cpp
 * \brief
 */

// #include "gather_v2.h"
#include "gather_v2_simd.h"

using namespace AscendC;
using namespace gatherv2;

// #define TILING_KEY_X_B64_INDEX_SIZE_64  10000000000000000031UL
// #define TILING_KEY_X_B32_INDEX_SIZE_64  10000000000000000021UL
// #define TILING_KEY_X_B16_INDEX_SIZE_64  10000000000000000011UL
// #define TILING_KEY_X_B8_INDEX_SIZE_64   10000000000000000001UL
// #define TILING_KEY_X_B64_INDEX_SIZE_32  10000000000000000030UL
// #define TILING_KEY_X_B32_INDEX_SIZE_32  10000000000000000020UL
// #define TILING_KEY_X_B16_INDEX_SIZE_32  10000000000000000010UL
// #define TILING_KEY_X_B8_INDEX_SIZE_32   10000000000000000000UL
// #define SIMD_TILING_KEY                 1000000099

// extern "C" __global__ __aicore__ void gather_v2(GM_ADDR x, GM_ADDR indices, GM_ADDR axis, GM_ADDR y,
//                                                 GM_ADDR workspace, GM_ADDR tiling) {
//     if (g_coreType == AIC) {
//       return;
//     }

//     GET_TILING_DATA(tilingData, tiling);
//     if (workspace == nullptr) {
//       return;
//     }
//     SetSysWorkspace(workspace);
//     GM_ADDR userWS = GetUserWorkspace(workspace);
//     if (userWS == nullptr) {
//       return;
//     }
//     auto t = &tilingData;
//     if (TILING_KEY_IS(TILING_KEY_X_B8_INDEX_SIZE_64)) {
//       Gatherv2<int8_t, DTYPE_INDICES, uint64_t> gatherv2Op;
//       gatherv2Op.Init(x, indices, axis, y, t);
//       gatherv2Op.Process();
//     } else if (TILING_KEY_IS(TILING_KEY_X_B16_INDEX_SIZE_64)) {
//       Gatherv2<int16_t, DTYPE_INDICES, uint64_t> gatherv2Op;
//       gatherv2Op.Init(x, indices, axis, y, t);
//       gatherv2Op.Process();
//     } else if (TILING_KEY_IS(TILING_KEY_X_B32_INDEX_SIZE_64)) {
//       Gatherv2<int32_t, DTYPE_INDICES, uint64_t> gatherv2Op;
//       gatherv2Op.Init(x, indices, axis, y, t);
//       gatherv2Op.Process();
//     } else if (TILING_KEY_IS(TILING_KEY_X_B64_INDEX_SIZE_64)) {
//       Gatherv2<int64_t, DTYPE_INDICES, uint64_t> gatherv2Op;
//       gatherv2Op.Init(x, indices, axis, y, t);
//       gatherv2Op.Process();
//     } else if (TILING_KEY_IS(TILING_KEY_X_B8_INDEX_SIZE_32)) {
//       Gatherv2<int8_t, DTYPE_INDICES, uint32_t> gatherv2Op;
//       gatherv2Op.Init(x, indices, axis, y, t);
//       gatherv2Op.Process();
//     } else if (TILING_KEY_IS(TILING_KEY_X_B16_INDEX_SIZE_32)) {
//       Gatherv2<int16_t, DTYPE_INDICES, uint32_t> gatherv2Op;
//       gatherv2Op.Init(x, indices, axis, y, t);
//       gatherv2Op.Process();
//     } else if (TILING_KEY_IS(TILING_KEY_X_B32_INDEX_SIZE_32)) {
//       Gatherv2<int32_t, DTYPE_INDICES, uint32_t> gatherv2Op;
//       gatherv2Op.Init(x, indices, axis, y, t);
//       gatherv2Op.Process();
//     } else if (TILING_KEY_IS(TILING_KEY_X_B64_INDEX_SIZE_32)) {
//       Gatherv2<int64_t, DTYPE_INDICES, uint32_t> gatherv2Op;
//       gatherv2Op.Init(x, indices, axis, y, t);
//       gatherv2Op.Process();
//     }
// }
extern "C" __attribute__((noinline)) __aicore__ void gather_v2_impl(__gm__ uint8_t* ios, __gm__ uint8_t* args, uint16_t tId, uint16_t tCnt)
{

    // AscendC::printf("[gather_v2_impl]tId:%d,tCnt:%d\n",tId,tCnt);

    // MegaKernel IO layout: ios[0]=x(data), ios[1]=index, ios[2]=y(output)
    // axis is handled via tiling data, not as an IO tensor
    // AscendC::printf("[gather_v2_impl]ios_ptr:%llx args_ptr2:%llx\n", ios, args);

    __gm__ uint64_t *ios_ptr = (__gm__ uint64_t*)ios;
    __gm__ uint8_t *x = (__gm__ uint8_t*)(ios_ptr[0]);
    __gm__ uint8_t *indices = (__gm__ uint8_t*)(ios_ptr[1]);
    __gm__ uint8_t *y = (__gm__ uint8_t*)(ios_ptr[2]);
    
    GM_ADDR x_gm = x;
    GM_ADDR indices_gm = indices;
    GM_ADDR y_gm = y;

    __gm__ TileOps::GatherV2TilingData *args_ptr2 = (__gm__ TileOps::GatherV2TilingData*)args;
    TileOps::GatherV2TilingData tiling;

    tiling.needCoreNum = args_ptr2->needCoreNum;
    tiling.batchSize = args_ptr2->batchSize;
    tiling.outerSize = args_ptr2->outerSize;
    tiling.gatherDimSize = args_ptr2->gatherDimSize;
    tiling.gatherSize = args_ptr2->gatherSize;
    tiling.innerSize = args_ptr2->innerSize;
    tiling.xSize = args_ptr2->xSize;
    tiling.indicesSize = args_ptr2->indicesSize;
    tiling.ySize = args_ptr2->ySize;
    tiling.negativeIndexSupport = args_ptr2->negativeIndexSupport;
    tiling.perCoreElements = args_ptr2->perCoreElements;
    tiling.lastCoreElements = args_ptr2->lastCoreElements;
    tiling.maxElement = args_ptr2->maxElement;
    tiling.indiceUbSize = args_ptr2->indiceUbSize;
    tiling.dtypeSize = args_ptr2->dtypeSize;
    tiling.supportOutOfBoundIndex = args_ptr2->supportOutOfBoundIndex;
    // AscendC::printf("[gather_v2_impl]ios_ptr:%llx x:%llx indices:%llx y:%llx\n", ios_ptr, x, indices, y);
    // AscendC::printf("[gather_v2_impl]tiling.needCoreNum:%d\n", tiling.needCoreNum);
    // AscendC::printf("[gather_v2_impl]tiling.batchSize:%d\n", tiling.batchSize);
    // AscendC::printf("[gather_v2_impl]tiling.outerSize:%d\n", tiling.outerSize);
    // AscendC::printf("[gather_v2_impl]tiling.gatherDimSize:%d\n", tiling.gatherDimSize);
    // AscendC::printf("[gather_v2_impl]tiling.gatherSize:%d\n", tiling.gatherSize);
    // AscendC::printf("[gather_v2_impl]tiling.innerSize:%d\n", tiling.innerSize);
    // AscendC::printf("[gather_v2_impl]tiling.xSize:%d\n", tiling.xSize);
    // AscendC::printf("[gather_v2_impl]tiling.indicesSize:%d\n", tiling.indicesSize);
    
    
    // GET_TILING_DATA(tilingData, tiling);
    // if (workspace == nullptr) {
    //   return;
    // }
    // SetSysWorkspace(workspace);
    // GM_ADDR userWS = GetUserWorkspace(workspace);
    // if (userWS == nullptr) {
    //   return;
    // }

    Gatherv2Simd<int32_t> gatherv2Op;
    gatherv2Op.Init(x_gm, indices_gm, nullptr, y_gm, &tiling);
    gatherv2Op.Process(tId, tCnt);

}

extern "C" __global__ __aicore__ void gather_v2(){
    gather_v2_impl(nullptr, nullptr, 0, 0);
}
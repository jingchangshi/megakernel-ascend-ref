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

/* !
 * \file moe_init_routing.cpp
 * \brief
 */
#include "kernel_operator.h"
#include "moe_gather_out.h"
#include "moe_mrgsort_out.h"
#include "moe_mrgsort.h"
#include "moe_sort_multi_core.h"
#include "moe_sort_one_core.h"
#include "moe_src_to_dst_op.h"
#include "moe_gather_out.h"
#include "moe_gather_out_small_activate_row.h"
#include "moe_init_routing_fullload.h"
#ifdef __DAV_C310__
#include "moe_src_to_dst_simt_op.h"
#endif

using namespace AscendC;
using namespace MoeInitRouting;
using namespace TileOps;

 __aicore__ inline void InitTilingData(const __gm__ uint8_t *tiling, MoeInitRoutingTilingData *const_data) {
     const __gm__ MoeInitRoutingTilingData *src = (const __gm__ MoeInitRoutingTilingData *)tiling;
     const_data->coreNum = src->coreNum;
     const_data->n = src->n;
     const_data->k = src->k;
     const_data->cols = src->cols;

     // VBSComputeTilingData
     const_data->vbsComputeParamsOp.needCoreNum = src->vbsComputeParamsOp.needCoreNum;
     const_data->vbsComputeParamsOp.perCoreElements = src->vbsComputeParamsOp.perCoreElements;
     const_data->vbsComputeParamsOp.perCoreLoops = src->vbsComputeParamsOp.perCoreLoops;
     const_data->vbsComputeParamsOp.perCorePerLoopElements = src->vbsComputeParamsOp.perCorePerLoopElements;
     const_data->vbsComputeParamsOp.perCoreLastLoopElements = src->vbsComputeParamsOp.perCoreLastLoopElements;
     const_data->vbsComputeParamsOp.lastCoreElements = src->vbsComputeParamsOp.lastCoreElements;
     const_data->vbsComputeParamsOp.lastCoreLoops = src->vbsComputeParamsOp.lastCoreLoops;
     const_data->vbsComputeParamsOp.lastCorePerLoopElements = src->vbsComputeParamsOp.lastCorePerLoopElements;
     const_data->vbsComputeParamsOp.lastCoreLastLoopElements = src->vbsComputeParamsOp.lastCoreLastLoopElements;
     const_data->vbsComputeParamsOp.oneLoopMaxElements = src->vbsComputeParamsOp.oneLoopMaxElements;

     // VMSMiddleComputeTilingData
     const_data->vmsMiddleComputeParamsOp.needCoreNum = src->vmsMiddleComputeParamsOp.needCoreNum;

     // SortOutComputeTilingData
     const_data->sortOutComputeParamsOp.oneLoopMaxElements = src->sortOutComputeParamsOp.oneLoopMaxElements;

     // GatherOutComputeTilingData srcToDstComputeParamsOp
     const_data->srcToDstComputeParamsOp.needCoreNum = src->srcToDstComputeParamsOp.needCoreNum;
     const_data->srcToDstComputeParamsOp.activateRows = src->srcToDstComputeParamsOp.activateRows;
     const_data->srcToDstComputeParamsOp.perCoreRows = src->srcToDstComputeParamsOp.perCoreRows;
     const_data->srcToDstComputeParamsOp.perCoreK = src->srcToDstComputeParamsOp.perCoreK;
     const_data->srcToDstComputeParamsOp.perCorePerLoopK = src->srcToDstComputeParamsOp.perCorePerLoopK;
     const_data->srcToDstComputeParamsOp.perCoreLastLoopK = src->srcToDstComputeParamsOp.perCoreLastLoopK;
     const_data->srcToDstComputeParamsOp.perCorePerLoopRows = src->srcToDstComputeParamsOp.perCorePerLoopRows;
     const_data->srcToDstComputeParamsOp.perCoreLastLoopRows = src->srcToDstComputeParamsOp.perCoreLastLoopRows;
     const_data->srcToDstComputeParamsOp.lastCoreRows = src->srcToDstComputeParamsOp.lastCoreRows;
     const_data->srcToDstComputeParamsOp.lastCoreK = src->srcToDstComputeParamsOp.lastCoreK;
     const_data->srcToDstComputeParamsOp.lastCorePerLoopK = src->srcToDstComputeParamsOp.lastCorePerLoopK;
     const_data->srcToDstComputeParamsOp.lastCoreLastLoopK = src->srcToDstComputeParamsOp.lastCoreLastLoopK;
     const_data->srcToDstComputeParamsOp.lastCorePerLoopRows = src->srcToDstComputeParamsOp.lastCorePerLoopRows;
     const_data->srcToDstComputeParamsOp.lastCoreLastLoopRows = src->srcToDstComputeParamsOp.lastCoreLastLoopRows;
     const_data->srcToDstComputeParamsOp.maxColsOneLoop = src->srcToDstComputeParamsOp.maxColsOneLoop;
     const_data->srcToDstComputeParamsOp.splitFlag = src->srcToDstComputeParamsOp.splitFlag;

     // GatherOutComputeTilingData gatherOutComputeParamsOp
     const_data->gatherOutComputeParamsOp.needCoreNum = src->gatherOutComputeParamsOp.needCoreNum;
     const_data->gatherOutComputeParamsOp.activateRows = src->gatherOutComputeParamsOp.activateRows;
     const_data->gatherOutComputeParamsOp.perCoreRows = src->gatherOutComputeParamsOp.perCoreRows;
     const_data->gatherOutComputeParamsOp.perCoreK = src->gatherOutComputeParamsOp.perCoreK;
     const_data->gatherOutComputeParamsOp.perCorePerLoopK = src->gatherOutComputeParamsOp.perCorePerLoopK;
     const_data->gatherOutComputeParamsOp.perCoreLastLoopK = src->gatherOutComputeParamsOp.perCoreLastLoopK;
     const_data->gatherOutComputeParamsOp.perCorePerLoopRows = src->gatherOutComputeParamsOp.perCorePerLoopRows;
     const_data->gatherOutComputeParamsOp.perCoreLastLoopRows = src->gatherOutComputeParamsOp.perCoreLastLoopRows;
     const_data->gatherOutComputeParamsOp.lastCoreRows = src->gatherOutComputeParamsOp.lastCoreRows;
     const_data->gatherOutComputeParamsOp.lastCoreK = src->gatherOutComputeParamsOp.lastCoreK;
     const_data->gatherOutComputeParamsOp.lastCorePerLoopK = src->gatherOutComputeParamsOp.lastCorePerLoopK;
     const_data->gatherOutComputeParamsOp.lastCoreLastLoopK = src->gatherOutComputeParamsOp.lastCoreLastLoopK;
     const_data->gatherOutComputeParamsOp.lastCorePerLoopRows = src->gatherOutComputeParamsOp.lastCorePerLoopRows;
     const_data->gatherOutComputeParamsOp.lastCoreLastLoopRows = src->gatherOutComputeParamsOp.lastCoreLastLoopRows;
     const_data->gatherOutComputeParamsOp.maxColsOneLoop = src->gatherOutComputeParamsOp.maxColsOneLoop;
     const_data->gatherOutComputeParamsOp.splitFlag = src->gatherOutComputeParamsOp.splitFlag;
 }

extern "C" __attribute__((noinline)) __aicore__ void moe_init_routing_impl(
        __gm__ uint8_t *args, uint16_t tileId, uint16_t numTiles)
{
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t *)args;
    GM_ADDR x = (GM_ADDR)(args_ptr[0]);
    GM_ADDR rowIdx = (GM_ADDR)(args_ptr[1]);
    GM_ADDR expertIdx = (GM_ADDR)(args_ptr[2]);
    GM_ADDR expandedX = (GM_ADDR)(args_ptr[3]);
    GM_ADDR expandedRowIdx = (GM_ADDR)(args_ptr[4]);
    GM_ADDR expandedExpertIdx = (GM_ADDR)(args_ptr[5]);
    GM_ADDR workspace = (GM_ADDR)(args_ptr[6]);
    GM_ADDR tiling = (GM_ADDR)(args_ptr[7]);
    uint64_t tilingKey = (uint64_t)(args_ptr[8]);
    GM_ADDR assistArr = (GM_ADDR)(args_ptr[9]);

    if (g_coreType == AIC) {
        return;
    }
    if (workspace == nullptr) {
        return;
    }

    MoeInitRoutingTilingData tilingData;
    InitTilingData(tiling, &tilingData);
   
    GM_ADDR userWS = workspace; //GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }

    auto t = &tilingData;
    if (tilingKey == 0) {
        TPipe sortPipe;
        MoeFullLoad<DTYPE_X> op;
        op.Init(x, rowIdx, expertIdx, expandedX, expandedRowIdx, expandedExpertIdx, userWS, t, &sortPipe, tileId, numTiles);
        op.Process();
        return;
    }

    TPipe sortPipe;
    // sort
    if (tilingKey == 1 || tilingKey == 3) {
        MoeSortOneCore op;
        op.Init(expertIdx, rowIdx, expandedExpertIdx, userWS, t, &sortPipe);
        op.Process(tileId, numTiles);
    } else if (tilingKey == 2 || tilingKey == 4) {
        MoeSortMultiCore op;
        op.Init(expertIdx, rowIdx, expandedExpertIdx/*sorted expertId*/, userWS/*dst_to_src*/, t, &sortPipe, tileId, numTiles);
        op.Process();
    }
    sortPipe.Destroy();

#ifdef __DAV_C310__
    MoeSrcToDstSimtOp srcToDstSimtOp;
    srcToDstSimtOp.Init(expandedRowIdx, userWS, t, tileId, numTiles);
    srcToDstSimtOp.Process();
#else
    TPipe srcToDstPipe;
    MoeSrcToDstOp srcToDstOp;
    srcToDstOp.Init(expandedRowIdx/*src_to_dst*/, userWS/*dst_to_src*/, assistArr, t, &srcToDstPipe, tileId, numTiles);
    srcToDstOp.Process();
    srcToDstPipe.Destroy();
#endif

    TPipe gatherPipe;
    if (tilingKey == 1 || tilingKey == 2) {
        MoeGatherOut<DTYPE_X> gatherOp;
        gatherOp.Init(x/*orign*/, expandedRowIdx/*src_to_dst*/, expandedX/*final*/, t, &gatherPipe, tileId, numTiles);
        gatherOp.Process();
    } else if (tilingKey == 3 || tilingKey == 4) {
        MoeGatherOutSmallActiveRow<DTYPE_X> gatherOp;
        gatherOp.Init(x, userWS, expandedRowIdx, expandedX, t, &gatherPipe, tileId, numTiles);
        gatherOp.Process();
    }
    gatherPipe.Destroy();
}

extern "C" __global__ __aicore__ void moe_init_routing()
{
    moe_init_routing_impl(nullptr, 0, 0);
}
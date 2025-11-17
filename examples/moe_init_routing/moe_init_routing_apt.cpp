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

extern "C" __attribute__((noinline)) __aicore__ void moe_init_routing_impl(
        __gm__ uint8_t *args, uint16_t tileId, uint16_t numTiles)
{
    // __gm__ uint64_t *args_ptr = (__gm__ uint64_t *)args;
    // GM_ADDR x = (GM_ADDR)(args_ptr[0]);
    // GM_ADDR rowIdx = (GM_ADDR)(args_ptr[1]);
    // GM_ADDR expertIdx = (GM_ADDR)(args_ptr[2]);
    // GM_ADDR expandedX = (GM_ADDR)(args_ptr[3]);
    // GM_ADDR expandedRowIdx = (GM_ADDR)(args_ptr[4]);
    // GM_ADDR expandedExpertIdx = (GM_ADDR)(args_ptr[5]);
    // GM_ADDR workspace = (GM_ADDR)(args_ptr[6]);
    // GM_ADDR tiling = (GM_ADDR)(args_ptr[7]);
    // uint64_t tilingKey = (uint64_t)(args_ptr[8]);
    // GM_ADDR assistArr = (GM_ADDR)(args_ptr[9]);

    
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t *)args;
    GM_ADDR x = (GM_ADDR)(args_ptr[0]);
    GM_ADDR rowIdx = (GM_ADDR)(args_ptr[1]);
    GM_ADDR expertIdx = (GM_ADDR)(args_ptr[2]);
    GM_ADDR expandedX = (GM_ADDR)(args_ptr[3]);
    GM_ADDR expandedRowIdx = (GM_ADDR)(args_ptr[4]);
    GM_ADDR expandedExpertIdx = (GM_ADDR)(args_ptr[5]);
    GM_ADDR workspace = (GM_ADDR)(args_ptr[6]);
    GM_ADDR assistArr = (GM_ADDR)(args_ptr[7]);

    if (g_coreType == AIC) {
        return;
    }
    if (workspace == nullptr) {
        return;
    }

    __gm__ MoeInitRoutingTilingData* ptr2 = (__gm__ MoeInitRoutingTilingData*)args;
    MoeInitRoutingTilingData tilingData;
    InitTilingData(args, &tilingData);
    uint64_t tilingKey = tilingData.tilingkey;
   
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
        if(tileId == 0){
            MoeSortOneCore op;
            op.Init(expertIdx, rowIdx, expandedExpertIdx, userWS, t, &sortPipe);
            op.Process(tileId, numTiles);
            return;
        }
    } else if (tilingKey == 2 || tilingKey == 4) {
        if(tileId < tilingData.vbsComputeParamsOp.needCoreNum){
            MoeSortMultiCore op;
            op.Init(expertIdx, rowIdx, expandedExpertIdx/*sorted expertId*/, userWS/*dst_to_src*/, t, &sortPipe, tileId, tilingData.vbsComputeParamsOp.needCoreNum);
            op.VBSProcess();
            return;
        }
        tileId -= tilingData.vbsComputeParamsOp.needCoreNum;
        int block_cnt = tilingData.vbsComputeParamsOp.needCoreNum;
        int round_tile = 0;
        int round = 1;
        while(block_cnt > MRG_LIST_NUM){
            round_tile = (block_cnt + MRG_LIST_NUM - 1) / MRG_LIST_NUM;
            block_cnt = (block_cnt + MRG_LIST_NUM - 1) / MRG_LIST_NUM;
            if(tileId < round_tile){
                MoeSortMultiCore op;
                op.Init(expertIdx, rowIdx, expandedExpertIdx/*sorted expertId*/, userWS/*dst_to_src*/, t, &sortPipe, tileId, tilingData.vbsComputeParamsOp.needCoreNum);
                op.SingleMSProcess(round);
                return;
            }
            tileId -= round_tile;
            assert(tileId >= 0);
            round++;
        }
        if(tileId < 1){
            MoeSortMultiCore op;
            op.Init(expertIdx, rowIdx, expandedExpertIdx/*sorted expertId*/, userWS/*dst_to_src*/, t, &sortPipe, tileId, tilingData.vbsComputeParamsOp.needCoreNum);
            op.SortOutProcess(round);
            return;
        }
        tileId--;
    }
    sortPipe.Destroy();

    if(tilingKey == 1 || tilingKey == 3) tileId--;
    assert(tileId >= 0);

    if(tileId >= 0 && tileId < tilingData.srcToDstComputeParamsOp.needCoreNum){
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
        return;
    }

    tileId -= tilingData.srcToDstComputeParamsOp.needCoreNum;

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
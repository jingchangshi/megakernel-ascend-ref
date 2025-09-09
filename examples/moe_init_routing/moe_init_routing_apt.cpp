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


inline [aicore] void InitTilingData(const __gm__ uint8_t *tiling, MoeInitRoutingTilingData *const_data) {
    const __gm__ uint32_t *src = (const __gm__ uint32_t *)tiling;
    uint32_t *dst = (uint32_t *)const_data;
    for (auto i = 0; i < sizeof(MoeInitRoutingTilingData) / 4; i++)
        *(dst + i) = *(src + i);
}

#define GET_TILING_DATA(tiling_data, tiling_arg) \
    MoeInitRoutingTilingData tiling_data;        \
    InitTilingData(tiling_arg, &tiling_data)


extern "C" __attribute__((noinline)) __aicore__ void moe_init_routing_impl(
        __gm__ uint8_t *args, uint16_t i, uint16_t j)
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

    if (g_coreType == AIC) {
        return;
    }

    GET_TILING_DATA(tilingData, tiling);
    if (workspace == nullptr) {
        return;
    }

    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }

    auto t = &tilingData;

    if (t->type == 0) {
        TPipe sortPipe;
        MoeFullLoad<DTYPE_X> op;
        op.Init(x, rowIdx, expertIdx, expandedX, expandedRowIdx, expandedExpertIdx, userWS, t, &sortPipe);
        op.Process();
        return;
    }

    TPipe sortPipe;
    // sort
    if (t->type == 1 || t->type == 3) {
        MoeSortOneCore op;
        op.Init(expertIdx, rowIdx, expandedExpertIdx, userWS, t, &sortPipe);
        op.Process();
    } else if (t->type == 2 || t->type == 4) {
        MoeSortMultiCore op;
        op.Init(expertIdx, rowIdx, expandedExpertIdx, userWS, t, &sortPipe);
        op.Process();
    }
    sortPipe.Destroy();

#ifdef __DAV_C310__
    MoeSrcToDstSimtOp srcToDstSimtOp;
    srcToDstSimtOp.Init(expandedRowIdx, userWS, t);
    srcToDstSimtOp.Process();
#else
    TPipe srcToDstPipe;
    MoeSrcToDstOp srcToDstOp;
    srcToDstOp.Init(expandedRowIdx, userWS, t, &srcToDstPipe);
    srcToDstOp.Process();
    srcToDstPipe.Destroy();
#endif

    TPipe gatherPipe;
    if (t->type == 1 || t->type == 2) {
        MoeGatherOut<DTYPE_X> gatherOp;
        gatherOp.Init(x, expandedRowIdx, expandedX, t, &gatherPipe);
        gatherOp.Process();
    } else if (t->type == 3 || t->type == 4) {
        MoeGatherOutSmallActiveRow<DTYPE_X> gatherOp;
        gatherOp.Init(x, userWS, expandedRowIdx, expandedX, t, &gatherPipe);
        gatherOp.Process();
    }
    gatherPipe.Destroy();
}

extern "C" __global__ __aicore__ void moe_init_routing()
{
    moe_init_routing_impl(nullptr, 0, 0);
}
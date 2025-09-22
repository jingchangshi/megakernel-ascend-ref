/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */


/*!
 * \file moe_finalize_routing_v2.cpp
 * \brief
 */
#include "moe_finalize_routing_v2_fp_db.h"
#include "moe_finalize_routing_v2_bf16.h"
#include "moe_finalize_routing_v2_fp_cuth.h"
#include "moe_finalize_routing_v2_fp_cuth_k2.h"
#include "moe_finalize_routing_v2_fp_cuth_k4.h"
#include "moe_finalize_routing_v2_fp_cutk.h"
#include "moe_finalize_routing_v2_bf16_cutk.h"
#include "moe_finalize_routing_v2_bf16_cuth.h"
#include "moe_finalize_routing_v2_bf16_cuth_k2.h"
#include "moe_finalize_routing_v2_bf16_cuth_k4.h"
#include "moe_finalize_routing_v2_fp_db_all_bias.h"
#include "moe_finalize_routing_v2_bf16_all_bias.h"
#include "moe_finalize_routing_v2_fp_cuth_k2_optimized.h"

#include "kernel_operator.h"
#include "../tiling/moe_finalize_routing_v2_tiling.h"

#define TILING_KEY_DTYPE_FLOAT_BIG_K_V2 20000
#define TILING_KEY_DTYPE_FLOAT16_BIG_K_V2 20001
#define TILING_KEY_DTYPE_BF16_BIG_K_V2 20002
#define TILING_KEY_DTYPE_BF16_V2 20003
#define TILING_KEY_DTYPE_FLOAT_DB_V2 20004
#define TILING_KEY_DTYPE_FLOAT16_DB_V2 20005
#define TILING_KEY_DTYPE_FLOAT_CUTH_K2_V2 20006
#define TILING_KEY_DTYPE_FLOAT16_CUTH_K2_V2 20007
#define TILING_KEY_DTYPE_BF16_CUTH_K2_V2 20008
#define TILING_KEY_DTYPE_FLOAT_CUTH_K4_V2 20009
#define TILING_KEY_DTYPE_FLOAT16_CUTH_K4_V2 20010
#define TILING_KEY_DTYPE_BF16_CUTH_K4_V2 20011
#define TILING_KEY_DTYPE_FLOAT_CUTH_V2 20012
#define TILING_KEY_DTYPE_FLOAT16_CUTH_V2 20013
#define TILING_KEY_DTYPE_BF16_CUTH_V2 20014
#define TILING_KEY_DTYPE_FLOAT_DB_ALL_BIAS_V2 20015
#define TILING_KEY_DTYPE_FLOAT16_DB_ALL_BIAS_V2 20016
#define TILING_KEY_DTYPE_BF16_ALL_BIAS_V2 20017
#define TILING_KEY_DTYPE_FLOAT_CUTH_NETWORK_V2 20018
#define TILING_KEY_DTYPE_FLOAT_BIG_K_V2_WITHOUT_BIAS 20019
#define TILING_KEY_DTYPE_FLOAT16_BIG_K_V2_WITHOUT_BIAS 20020
#define TILING_KEY_DTYPE_BF16_BIG_K_V2_WITHOUT_BIAS 20021
#define TILING_KEY_DTYPE_BF16_V2_WITHOUT_BIAS 20022
#define TILING_KEY_DTYPE_FLOAT_DB_V2_WITHOUT_BIAS 20023
#define TILING_KEY_DTYPE_FLOAT16_DB_V2_WITHOUT_BIAS 20024
#define TILING_KEY_DTYPE_FLOAT_CUTH_K2_V2_WITHOUT_BIAS 20025
#define TILING_KEY_DTYPE_FLOAT16_CUTH_K2_V2_WITHOUT_BIAS 20026
#define TILING_KEY_DTYPE_BF16_CUTH_K2_V2_WITHOUT_BIAS 20027
#define TILING_KEY_DTYPE_FLOAT_CUTH_K4_V2_WITHOUT_BIAS 20028
#define TILING_KEY_DTYPE_FLOAT16_CUTH_K4_V2_WITHOUT_BIAS 20029
#define TILING_KEY_DTYPE_BF16_CUTH_K4_V2_WITHOUT_BIAS 20030
#define TILING_KEY_DTYPE_FLOAT_CUTH_V2_WITHOUT_BIAS 20031
#define TILING_KEY_DTYPE_FLOAT16_CUTH_V2_WITHOUT_BIAS 20032
#define TILING_KEY_DTYPE_BF16_CUTH_V2_WITHOUT_BIAS 20033
#define TILING_KEY_DTYPE_FLOAT_DB_ALL_BIAS_V2_WITHOUT_BIAS 20034
#define TILING_KEY_DTYPE_FLOAT16_DB_ALL_BIAS_V2_WITHOUT_BIAS 20035
#define TILING_KEY_DTYPE_BF16_ALL_BIAS_V2_WITHOUT_BIAS 20036

using namespace MoeFinalizeRoutingV2;
using namespace TileOps;
inline __aicore__ void InitTilingData(const __gm__ MoeFinalizeRoutingV2TilingData *p_tilingdata,
MoeFinalizeRoutingV2TilingData &tilingdata)
{
    tilingdata.totalCoreNum = p_tilingdata->totalCoreNum;
    tilingdata.usedCoreNum = p_tilingdata->usedCoreNum;
    tilingdata.skip2IsNull = p_tilingdata->skip2IsNull;
    tilingdata.biasRowNum = p_tilingdata->biasRowNum;
    tilingdata.totalRowNum = p_tilingdata->totalRowNum;
    tilingdata.H = p_tilingdata->H;
    tilingdata.normalH = p_tilingdata->normalH;
    tilingdata.unnormalH = p_tilingdata->unnormalH;
    tilingdata.hSliceNum = p_tilingdata->hSliceNum;
    tilingdata.normalK = p_tilingdata->normalK;
    tilingdata.unnormalK = p_tilingdata->unnormalK;
    tilingdata.kSliceNum = p_tilingdata->kSliceNum;
    tilingdata.K = p_tilingdata->K;
    tilingdata.normalCoreHandleNum = p_tilingdata->normalCoreHandleNum;
    tilingdata.normalCoreLoopNum = p_tilingdata->normalCoreLoopNum;
    tilingdata.normalCoreHandleNumPerLoop = p_tilingdata->normalCoreHandleNumPerLoop;
    tilingdata.normalCoreHandleNumTailLoop = p_tilingdata->normalCoreHandleNumTailLoop;
    tilingdata.tailCoreHandleNum = p_tilingdata->tailCoreHandleNum;
    tilingdata.tailCoreLoopNum = p_tilingdata->tailCoreLoopNum;
    tilingdata.tailCoreHandleNumPerLoop = p_tilingdata->tailCoreHandleNumPerLoop;
    tilingdata.tailCoreHandleNumTailLoop = p_tilingdata->tailCoreHandleNumTailLoop;
    tilingdata.tilingKey = p_tilingdata->tilingKey;
    tilingdata.skip1IsNull = p_tilingdata->skip1IsNull;
    tilingdata.dropPadMode = p_tilingdata->dropPadMode;
    tilingdata.scalesIsNull = p_tilingdata->scalesIsNull;
}
//#define GET_TILING_DATA(tiling_data, tiling_arg)           \
//    TileOps::MoeFinalizeRoutingV2TilingData tiling_data;          \
//    InitTilingData(tiling_arg, &(tiling_data))

//extern "C" __attribute__((noinline)) __aicore__ void moe_finalize_routing_v2_impl(__gm__ uint8_t* args, uint16_t i, uint16_t j)
//{
//}

inline __aicore__ bool TilingKeyIs(MoeFinalizeRoutingV2TilingData &tilingData, int64_t tilingKey)
{
    return tilingKey == tilingData.tilingKey;
}

// CUDA内核函数，用于执行一种称为“moe_finalize_routing_v2”的操作，通常用于处理大规模并行计算中的路由问题
extern "C" __attribute__((noinline)) __aicore__ void moe_finalize_routing_v2_impl(__gm__ uint8_t* args, uint16_t i, uint16_t j)
{
    // 通过GetUserWorkspace(workspace)获取用户工作空间地址。如果获取失败（即返回nullptr），则直接返回，不执行后续操作。

    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    GM_ADDR expandedPermutedRows = (GM_ADDR)(args_ptr[0]);
    GM_ADDR expandedSrcToDstRow = (GM_ADDR)(args_ptr[1]);
    GM_ADDR skip1 = (GM_ADDR)(args_ptr[2]);
    GM_ADDR skip2 = (GM_ADDR)(args_ptr[3]);
    GM_ADDR bias = (GM_ADDR)(args_ptr[4]);
    GM_ADDR scales = (GM_ADDR)(args_ptr[5]);
    GM_ADDR expertForSourceRow = (GM_ADDR)(args_ptr[6]);
    GM_ADDR out = (GM_ADDR)(args_ptr[7]);
    GM_ADDR userWS = (GM_ADDR)(args_ptr[8]);
    //GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }

    // 初始化管道：创建一个TPipe对象，用于管理并行计算中的任务调度和同步
    TPipe pipe;

    // 获取Tiling数据：使用GET_TILING_DATA(tilingData, tiling)宏获取Tiling数据，这些数据用于配置计算任务。
    MoeFinalizeRoutingV2TilingData tilingData;
    InitTilingData((const __gm__ MoeFinalizeRoutingV2TilingData*)args, tilingData);

// TilingKeyIs(tilingData, TILING_KEY_DTYPE_BF16_V2_WITHOUT_BIAS)
#if 0
    // 创建并初始化操作对象：创建一个MoeFinalizeRoutingV2::MoeFinalizeRoutingV2BF16<bfloat16_t, false>类型的对象op，
    MoeFinalizeRoutingV2::MoeFinalizeRoutingV2BF16<bfloat16_t, false> op(tilingData, pipe);
    // 使用输入参数初始化MoeFinalizeRoutingV2BF16对象
    op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
            expertForSourceRow, out, userWS, i);
    // 调用op.Process()方法，开始执行路由操作。这个方法会根据初始化的参数和配置进行计算，并将结果存储在指定的输出位置。
    op.Process(i);
#else

    if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT_BIG_K_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCutK<float, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT16_BIG_K_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCutK<half, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_BF16_BIG_K_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2Bf16CutK<bfloat16_t, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_BF16_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2BF16<bfloat16_t, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT_DB_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpDb<float, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT16_DB_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpDb<half, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT_CUTH_K2_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCuthK2<float, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT16_CUTH_K2_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCuthK2<half, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_BF16_CUTH_K2_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2Bf16CuthK2<bfloat16_t, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    }
    else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT_CUTH_K4_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCuthK4<float, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT16_CUTH_K4_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCuthK4<half, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_BF16_CUTH_K4_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2Bf16CuthK4<bfloat16_t, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    }
    else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT_CUTH_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCuth<float, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT16_CUTH_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCuth<half, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_BF16_CUTH_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2Bf16Cuth<bfloat16_t, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT_DB_ALL_BIAS_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpDbAllBias<float, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT16_DB_ALL_BIAS_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpDbAllBias<half, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_BF16_ALL_BIAS_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2BF16AllBias<bfloat16_t, true> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT_CUTH_NETWORK_V2)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCuthK2Optimized<float> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT_BIG_K_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCutK<float, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT16_BIG_K_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCutK<half, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_BF16_BIG_K_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2Bf16CutK<bfloat16_t, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_BF16_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2BF16<bfloat16_t, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT_DB_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpDb<float, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT16_DB_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpDb<half, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT_CUTH_K2_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCuthK2<float, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT16_CUTH_K2_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCuthK2<half, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_BF16_CUTH_K2_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2Bf16CuthK2<bfloat16_t, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    }
    else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT_CUTH_K4_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCuthK4<float, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT16_CUTH_K4_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCuthK4<half, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_BF16_CUTH_K4_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2Bf16CuthK4<bfloat16_t, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    }
    else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT_CUTH_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCuth<float, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT16_CUTH_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpCuth<half, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_BF16_CUTH_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2Bf16Cuth<bfloat16_t, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT_DB_ALL_BIAS_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpDbAllBias<float, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_FLOAT16_DB_ALL_BIAS_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2FpDbAllBias<half, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    } else if (TilingKeyIs(tilingData, TILING_KEY_DTYPE_BF16_ALL_BIAS_V2_WITHOUT_BIAS)) {
        MoeFinalizeRoutingV2::MoeFinalizeRoutingV2BF16AllBias<bfloat16_t, false> op(tilingData, pipe);
        op.Init(expandedPermutedRows, expandedSrcToDstRow, skip1, skip2, bias, scales,
                expertForSourceRow, out, userWS, i);
        op.Process(i);
    }
#endif
}

extern "C" __global__ __aicore__ void moe_finalize_routing_v2(){
    moe_finalize_routing_v2_impl(nullptr, 0, 0);
}

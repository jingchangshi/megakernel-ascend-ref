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
#include "../tiling/rms_norm_tiling_data.h"
#include "rms_norm_split_d.h"
#include "rms_norm.h"

using namespace AscendC;
using namespace AsdOps;

inline __aicore__ void InitTilingData(const __gm__ uint8_t *p_tilingdata,
                                      RmsNormForwardTilingData *tilingdata)
{
    tilingdata->numRow = (*(const __gm__ uint32_t *)(p_tilingdata + 0));
    tilingdata->numCol = (*(const __gm__ uint32_t *)(p_tilingdata + 4));
    tilingdata->blockFactor = (*(const __gm__ uint32_t *)(p_tilingdata + 8));
    tilingdata->rowFactor = (*(const __gm__ uint32_t *)(p_tilingdata + 12));
    tilingdata->ubFactor = (*(const __gm__ uint32_t *)(p_tilingdata + 16));
    tilingdata->epsilon = (*(const __gm__ float *)(p_tilingdata + 20));
    tilingdata->avgFactor = (*(const __gm__ float *)(p_tilingdata + 24));
    tilingdata->tilingkey = (*(const __gm__ uint32_t *)(p_tilingdata + 28));
}

#define GET_TILING_DATA(tiling_data, tiling_arg)           \
    AsdOps::RmsNormForwardTilingData tiling_data;          \
    InitTilingData(tiling_arg, &(tiling_data))




extern "C" __attribute__((noinline)) __aicore__ void rms_norm_forward_impl(GM_ADDR args, uint16_t i, uint16_t j)
                                                    //    GM_ADDR x, GM_ADDR gamma,
                                                    //    GM_ADDR y,
                                                    //    GM_ADDR rstd, GM_ADDR tiling)
{
    __gm__ uint64_t *args_ptr = (__gm__ uint64_t*)args;
    GM_ADDR x = (GM_ADDR)(args_ptr[0]);
    GM_ADDR gamma = (GM_ADDR)(args_ptr[1]);
    GM_ADDR y = (GM_ADDR)(args_ptr[2]);
    GM_ADDR rstd = (GM_ADDR)(args_ptr[3]);

    __gm__ RmsNormForwardTilingData *ptr2 = (__gm__ RmsNormForwardTilingData*)args;
    RmsNormForwardTilingData tilingData;
    tilingData.numRow = ptr2->numRow;
    tilingData.numCol = ptr2->numCol;
    tilingData.stride = ptr2->stride;
    tilingData.blockFactor = ptr2->blockFactor;
    tilingData.rowFactor = ptr2->rowFactor;
    tilingData.ubFactor = ptr2->ubFactor;
    tilingData.epsilon = ptr2->epsilon;
    tilingData.avgFactor = ptr2->avgFactor;
    tilingData.tilingkey = ptr2->tilingkey;

    uint64_t current_work_idx= i;
    uint64_t total_row_num= j;
    uint32_t dtypekey= tilingData.tilingkey;
    if (dtypekey==10) { // 进入half分支
        KernelRmsNorm<half> op;
        op.Init(x, gamma, y, rstd, tilingData.numRow, tilingData.numCol, tilingData.stride, tilingData.blockFactor,
                tilingData.rowFactor, tilingData.ubFactor, tilingData.epsilon, tilingData.avgFactor,
                current_work_idx, total_row_num);
        op.Process();
    } 
    else if (dtypekey==20) { // 进入float分支
        KernelRmsNorm<float> op;
        op.Init(x, gamma, y, rstd, tilingData.numRow, tilingData.numCol, tilingData.stride, tilingData.blockFactor,
                tilingData.rowFactor, tilingData.ubFactor, tilingData.epsilon, tilingData.avgFactor,
                current_work_idx, total_row_num);
        op.Process();
    } else if (dtypekey==30) { // 进入bfloat16分支
        KernelRmsNorm<bfloat16_t> op;
        op.Init(x, gamma, y, rstd, tilingData.numRow, tilingData.numCol, tilingData.stride, tilingData.blockFactor,
                tilingData.rowFactor, tilingData.ubFactor, tilingData.epsilon, tilingData.avgFactor,
                current_work_idx, total_row_num);
        op.Process();
    } else if (dtypekey==11) { // 进入half_SplitD分支
        KernelRmsNormSplitD<half> op;
        op.Init(x, gamma, y, rstd, tilingData.numRow, tilingData.numCol, tilingData.stride, tilingData.blockFactor,
                tilingData.rowFactor, tilingData.ubFactor, tilingData.epsilon, tilingData.avgFactor,
                current_work_idx, total_row_num);
        op.Process();
    } else if (dtypekey==21) { // 进入float_SplitD分支
        KernelRmsNormSplitD<float> op;
        op.Init(x, gamma, y, rstd, tilingData.numRow, tilingData.numCol, tilingData.stride, tilingData.blockFactor,
                tilingData.rowFactor, tilingData.ubFactor, tilingData.epsilon, tilingData.avgFactor,
                current_work_idx, total_row_num);
        op.Process();
    } else if (dtypekey==31) { // 进入bfloat16_SplitD分支
        KernelRmsNormSplitD<bfloat16_t> op;
        op.Init(x, gamma, y, rstd, tilingData.numRow, tilingData.numCol, tilingData.stride, tilingData.blockFactor,
                tilingData.rowFactor, tilingData.ubFactor, tilingData.epsilon, tilingData.avgFactor,
                current_work_idx, total_row_num);
        op.Process();
    }
}

extern "C" __global__ __aicore__ void rms_norm_forward()
{
    rms_norm_forward_impl(nullptr,0,0);
    return ;
}
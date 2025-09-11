/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_tiling.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_H_

#include <cstdint>
#include <climits>
#include <cstdio>

namespace AsdOps {
    
using Status = uint32_t;
constexpr uint32_t UB_SIZE = 192 * 1024;

struct AddRmsNormForwardTilingData {
    uint32_t numRow;
    uint32_t numCol;
    uint32_t blockFactor;
    uint32_t rowFactor;
    uint32_t ubFactor;
    float epsilon;
    float avgFactor;
    uint32_t tilingkey;
};

struct TilingTensor{
    uint64_t DimCnt;
    uint32_t *info;
    uint32_t dtype;
    uint32_t* GetShape()
    {
        return info;
    }
    uint64_t size()
    {
        return DimCnt;
    }
    uint64_t GetNumel()
    {
        uint64_t res=1;
        for(int i = 0; i < DimCnt; ++i){
            res *= info[i];
            if(res > UINT_MAX)return -1;
        }
        return res;
    }
};

template <typename T>
static T CeilDiv(T x, T y)
{
    return y == 0 ? x : (x + y - 1) / y;
}

Status AddRmsNormTiling(TilingTensor xTensor,TilingTensor gammaTensor,
                        const float epsilon, AddRmsNormForwardTilingData *tiling_);

}  // namespace optiling

#endif  // OPS_BUILT_IN_OP_TILING_RUNTIME_ADD_RMS_NORM_H_

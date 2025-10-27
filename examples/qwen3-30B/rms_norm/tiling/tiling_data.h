#ifndef ASCEND_OPS_RMSNORMFORWARD_TILING_DATA_H
#define ASCEND_OPS_RMSNORMFORWARD_TILING_DATA_H

#include <cstdint>
#include <climits>
#include <cstdio>
// #include <mki/utils/assert/assert.h>
// #include <mki/utils/log/log.h>
// #include <mki/utils/platform/platform_info.h>
// #include <mki/launch_param.h>
// #include <mki/kernel_info.h>
#include "../../add_rms_norm/tiling/add_rms_norm_tiling.h"
#include <vector>

namespace AsdOps {

struct RmsNormForwardTilingData {
    void* InputX;
    void* InputGamma;
    void* OutputY;
    void* OutputRstd;
    uint32_t numRow;
    uint32_t numCol;
    uint32_t stride;
    uint32_t blockFactor;
    uint32_t rowFactor;
    uint32_t ubFactor;
    float epsilon;
    float avgFactor;
    uint32_t tilingkey;
};

using Status = uint32_t;

inline Status RmsNormTiling(void* InputX, void* InputGamma, void* OutputY, void* OutputRstd,
                        TilingTensor xTensor,TilingTensor gammaTensor,
                        const float epsilon, RmsNormForwardTilingData *tiling_, int dtype, uint32_t stride)
{
    if(tiling_==nullptr)return puts("tiling ptr is null"), WRONG_STATUS;
    auto xShape = xTensor.GetShape();
    auto gammaShape = gammaTensor.GetShape();
    uint32_t ubFactor = UB_FACTOR_B16;
    uint32_t numCore = 20;
    uint32_t numCol = static_cast<uint32_t>(gammaTensor.GetNumel());
    float avgFactor = (numCol == 0) ? 0 : 1.0 / numCol;
    size_t xDimNum = xTensor.size();
    size_t gammaDimNum = gammaTensor.size();
    int64_t numRowTmp = 1;
    int32_t startDim = xDimNum - gammaDimNum;
    if(startDim<0)return puts("x's dim should greater than gamma's dim!"), WRONG_STATUS;
    for (size_t i = 0; i < xDimNum - gammaDimNum; i++) {
        if(xShape[i] > 0 && numRowTmp <= UINT_MAX / xShape[i])numRowTmp *= xShape[i];
        else return puts("numRowTmp is invalid!"), WRONG_STATUS;
    }
    // for (size_t i = startDim; i < xDimNum; i++) {
    //     if(xShape[i] != gammaShape[i - startDim])return puts("gamma shape invalid!"), WRONG_STATUS;
    // }
    uint32_t numRow = static_cast<uint32_t>(numRowTmp);
    uint32_t blockFactor = 1;
    uint32_t tileNum = CeilDiv(numRow, numCore * blockFactor);
    blockFactor *= tileNum;

    uint32_t rowFactor = 64;
    auto dataType = dtype;
    uint32_t dtypeKey = DTYPE_KEY_FP16;
    if (dataType == TENSOR_DTYPE_FLOAT) {
        dtypeKey = DTYPE_KEY_FP32;
        ubFactor = UB_FACTOR_B32;
    }
    if (dataType == TENSOR_DTYPE_BF16) {
        dtypeKey = DTYPE_KEY_BF16;
    }
    uint32_t splitD = numCol > ubFactor ? 1 : 0;

    uint32_t tilingKey = dtypeKey * DTYPE_KEY_WEIGHT + splitD;
    tiling_->numRow = numRow;
    tiling_->numCol = numCol;
    tiling_->stride = stride;
    tiling_->blockFactor = blockFactor;
    tiling_->rowFactor = rowFactor;
    tiling_->ubFactor = ubFactor;
    tiling_->epsilon = epsilon;
    tiling_->avgFactor = avgFactor;
    tiling_->tilingkey = tilingKey;
    tiling_->InputX = InputX;
    tiling_->InputGamma = InputGamma;
    tiling_->OutputY = OutputY;
    tiling_->OutputRstd = OutputRstd;
    return puts("Tiling success!"),OK_STATUS;
}

}  // namespace AsdOps

#endif
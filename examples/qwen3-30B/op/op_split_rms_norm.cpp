//
// Created by x00464572 on 2025/10/27.
//
#include "op_split_rms_norm.h"
#include <experiment/runtime/runtime/kernel.h>
#include <experiment/runtime/runtime/rt_ffts.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <cstdint>

#include "megakernel.h"
#include "data_pack.h"
#include "helper_funcs.hpp"
#include "prof_utils.h"
#include "fp16_t.h"
#include "bfloat16.h"
#include "rms_norm_tiling_data.h"
#include "logger.h"
using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;
namespace Mega {
template <typename DataType>
Result OpRunnerSplitRmsNorm<DataType>::Build(OpGraphTileConverter &Converter)
{
    uint32_t num_token = OpArgs.num_token;
    uint32_t hidden_size = stride_;

    Mega::TilingTensor xShape, gammaShape, yShape, rstdShape;

    //目前设置的向量的dim是GAMMADIM=2，有XDIM-GAMMADIM个向量
    xShape = Mega::TilingTensor(2, {num_token, strideQKV});
    gammaShape = Mega::TilingTensor(1, {hidden_size});
    yShape = Mega::TilingTensor(2, {num_token, stride_});
    rstdShape = Mega::TilingTensor(1, {num_token});

    const float epsilon = 1e-6;

    InputYSize_ = yShape.GetNumel() * sizeof(DataType);
    RstdSize_ = rstdShape.GetNumel() * sizeof(float);
    GenerateOutput();

    auto rms_norm_args = (Mega::RmsNormForwardTilingData *)malloc(sizeof(Mega::RmsNormForwardTilingData));
    if (Mega::RmsNormTiling((void *)((DataType *)OpInput_[0] + Offset), OpInput_[1], OpOutput_[0], OpOutput_[1], xShape,
                            gammaShape, epsilon, rms_norm_args, 2, xShape.info[1])) {
        p_err("RmsNormTiling Tiling fault!");
        return MEGA_ERROR;
    }
    p_debug("[tile info rms_norm] numRow %d\n"
            "[tile info rms_norm] numCol %d\n"
            "[tile info rms_norm] blockFactor %d\n"
            "[tile info rms_norm] rowFactor %d\n"
            "[tile info rms_norm] ubFactor %d\n"
            "[tile info rms_norm] epsilon %.4f\n"
            "[tile info rms_norm] avgFactor %.4f\n"
            "[tile info rms_norm] tilingkey %d\n",
            rms_norm_args->numRow, rms_norm_args->numCol, rms_norm_args->stride, rms_norm_args->blockFactor,
            rms_norm_args->rowFactor, rms_norm_args->ubFactor, rms_norm_args->epsilon, rms_norm_args->avgFactor,
            rms_norm_args->tilingkey);
    //InputGamma
    auto inputGammaNode = std::make_shared<InputNode>(weight_, std::vector<int>{int(gammaShape.info[0])});

    auto RmsNormNode = std::make_shared<OpNode>(
        OpOutput_, OpInput_,
        std::vector<std::vector<int>>{{int(yShape.info[0]), int(yShape.info[1])}, {int(rstdShape.info[0])}},
        // int(yShape.info[0] / rms_norm_args->blockFactor),
        std::vector<TileInfo>{TileInfo(std::vector<int>{int(rms_norm_args->blockFactor), int(yShape.info[1])}),
                              TileInfo({int(rms_norm_args->blockFactor)})},
        "rms_norm_forward", "rms_norm_op.o", rms_norm_args, sizeof(*rms_norm_args), 1);

    Converter.addInputNode(inputGammaNode);

    Converter.addOp(RmsNormNode);

    return 0;
}
template <typename DataType>
Result OpRunnerSplitRmsNorm<DataType>::GenerateOutput()
{
    DataType *OutputY_device;
    float *OutputRstd_device;
    CHECK_ACL(aclrtMalloc((void **)&OutputY_device, InputYSize_, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputRstd_device, RstdSize_, ACL_MEM_MALLOC_HUGE_FIRST));
    OpOutput_.push_back(OutputY_device);
    OpOutput_.push_back(OutputRstd_device);
    return 0;
}
template class OpRunnerSplitRmsNorm<bfloat16>;  // 实例化整个类
}
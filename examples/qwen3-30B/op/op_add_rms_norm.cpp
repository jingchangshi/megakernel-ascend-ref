//
// Created by x00464572 on 2025/10/27.
//
#include "op_add_rms_norm.h"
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
#include "add_rms_norm_tiling.h"
#include "data_type.h"
#include "logger.h"
namespace Mega {
    template <typename DataType>
Result OpRunnerAddRmsNorm<DataType>::Build(OpGraphTileConverter &Converter)
{
    Mega::TilingTensor xShape, x1Shape, x2Shape, gammaShape, yShape, rstdShape;

    //目前设置的向量的dim是GAMMADIM=2，有XDIM-GAMMADIM个向量
    //输入向量x的类型DTYPE 0：half 1：float 2：bfloat16_t
    //rstd是均方根的倒数，固定设置为float类型

    uint32_t num_token = OpArgs.num_token;
    uint32_t hidden_size = OpArgs.hidden_size;

    xShape = Mega::TilingTensor(2, {num_token, hidden_size});
    x1Shape = Mega::TilingTensor(2, {num_token, hidden_size});
    x2Shape = Mega::TilingTensor(2, {num_token, hidden_size});
    gammaShape = Mega::TilingTensor(1, {hidden_size});
    yShape = Mega::TilingTensor(2, {num_token, hidden_size});
    rstdShape = Mega::TilingTensor(1, {num_token});

    uint64_t InputXSize = xShape.GetNumel() * sizeof(DataType);
    uint64_t InputGammaSize = gammaShape.GetNumel() * sizeof(DataType);
    uint64_t RstdSize = rstdShape.GetNumel() * sizeof(float);

    std::vector<bfloat16> InputX1_host(num_token * hidden_size);
    std::vector<bfloat16> InputX2_host(num_token * hidden_size);

    fill_random<bfloat16>(InputX1_host, -2.0f, 2.0f);
    fill_random<bfloat16>(InputX2_host, -2.0f, 2.0f);

    void *InputX1_device = OpInput_[0];
    void *InputX2_device = OpInput_[1];
    // void *InputX2_device;
    bfloat16 *OutputX_device;
    bfloat16 *OutputY_device;
    float *OutputRstd_device;

    CHECK_ACL(aclrtMalloc((void **)&OutputX_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputY_device, InputXSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc((void **)&OutputRstd_device, RstdSize, ACL_MEM_MALLOC_HUGE_FIRST));

    const float epsilon = 1e-6;

    uint64_t TilingSize = sizeof(Mega::AddRmsNormForwardTilingData);
    auto *add_rms_norm_args = (Mega::AddRmsNormForwardTilingData *)malloc(TilingSize);
    uint32_t dType = 0;
    if (__is_same(DataType ,bfloat16)) {
        p_debug("[tile info add_rms_norm] data type  bfloat16 \n");
        dType = TENSOR_DTYPE_BF16;
    } else if (__is_same(DataType , float)) {
        dType = TENSOR_DTYPE_FLOAT;
    } else {
        p_err("data type error");
        return MEGA_ERROR;
    }
    if (Mega::AddRmsNormTiling(InputX1_device, InputX2_device, weight_, OutputX_device, OutputY_device,
                               OutputRstd_device, xShape, gammaShape, epsilon, add_rms_norm_args, dType)) {
        p_err("Tiling fault!");
        return MEGA_ERROR;
    }
    p_debug("[tile info add_rms_norm] numRow %d\n"
            "[tile info add_rms_norm] numCol %d\n"
            "[tile info add_rms_norm] blockFactor %d\n"
            "[tile info add_rms_norm] rowFactor %d\n"
            "[tile info add_rms_norm] ubFactor %d\n"
            "[tile info add_rms_norm] epsilon %.4f\n"
            "[tile info add_rms_norm] avgFactor %.4f\n"
            "[tile info add_rms_norm] tilingkey %d\n", add_rms_norm_args->numRow, add_rms_norm_args->numCol,
            add_rms_norm_args->blockFactor, add_rms_norm_args->rowFactor, add_rms_norm_args->ubFactor,
            add_rms_norm_args->epsilon, add_rms_norm_args->avgFactor, add_rms_norm_args->tilingkey);

    auto inputX1Node =
        std::make_shared<InputNode>(InputX1_device, std::vector<int>{int(xShape.info[0]), int(xShape.info[1])});

    auto inputX2Node =
        std::make_shared<InputNode>(InputX2_device, std::vector<int>{int(xShape.info[0]), int(xShape.info[1])});
    //InputGamma

    auto inputGammaNode = std::make_shared<InputNode>(weight_, std::vector<int>{int(gammaShape.info[0])});

    auto AddRmsNormNode = std::make_shared<OpNode>(
        std::vector<void *>{OutputX_device, OutputY_device, OutputRstd_device},
        std::vector<void *>{InputX1_device, InputX2_device, weight_},
        std::vector<std::vector<int>>{{int(xShape.info[0]), int(xShape.info[1])},
                                      {int(xShape.info[0]), int(xShape.info[1])},
                                      {int(xShape.info[0])}},
        std::vector<TileInfo>{TileInfo(std::vector<int>{int(add_rms_norm_args->blockFactor), int(xShape.info[1])}),
                              TileInfo(std::vector<int>{int(add_rms_norm_args->blockFactor), int(xShape.info[1])}),
                              TileInfo(std::vector<int>{int(add_rms_norm_args->blockFactor)})},
        "add_rms_norm", "add_rms_norm_op.o", add_rms_norm_args, sizeof(*add_rms_norm_args), 1);

    // Converter.addInputNode(inputX1Node);
    // Converter.addInputNode(inputX2Node);
    Converter.addInputNode(inputGammaNode);

    Converter.addOp(AddRmsNormNode);

    OpOutput_.push_back(OutputY_device);
    OpOutput_.push_back(OutputX_device);
    return MEGA_OK;
}
    template class OpRunnerAddRmsNorm<bfloat16>; // 实例化整个类
}
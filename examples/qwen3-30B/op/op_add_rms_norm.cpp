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
#include <mutex>

#include "megakernel.h"
#include "data_pack.h"
#include "helper_funcs.hpp"
#include "prof_utils.h"
#include "add_rms_norm_tiling.h"
#include "data_type.h"
#include "logger.h"
namespace Mega {
template <typename DataType>
Result OpRunnerAddRmsNorm<DataType>::Build(OpGraphTileConverter &Converter, uint32_t layerId)
{
    Mega::TilingTensor xShape, x1Shape, x2Shape, gammaShape, yShape, rstdShape;

    //目前设置的向量的dim是GAMMADIM=2，有XDIM-GAMMADIM个向量
    //输入向量x的类型DTYPE 0：half 1：float 2：bfloat16_t
    //rstd是均方根的倒数，固定设置为float类型
    void *InputX1_device = OpInput_[0];
    void *InputX2_device = OpInput_[1];
    const float epsilon = 1e-6;
    uint32_t num_token = OpArgs.batch_size * OpArgs.seq_len;
    uint32_t hidden_size = OpArgs.hidden_size;

    xShape = Mega::TilingTensor(2, {num_token, hidden_size});
    x1Shape = Mega::TilingTensor(2, {num_token, hidden_size});
    x2Shape = Mega::TilingTensor(2, {num_token, hidden_size});
    gammaShape = Mega::TilingTensor(1, {hidden_size});
    yShape = Mega::TilingTensor(2, {num_token, hidden_size});
    rstdShape = Mega::TilingTensor(1, {num_token});
    InputXSize_ = xShape.GetNumel() * sizeof(DataType);
    RstdSize_ = rstdShape.GetNumel() * sizeof(float);
    uint64_t TilingSize = sizeof(Mega::AddRmsNormForwardTilingData);
    auto *add_rms_norm_args = (Mega::AddRmsNormForwardTilingData *)malloc(TilingSize);
    uint32_t dType = 0;
    if (__is_same(DataType, bfloat16)) {
//        p_debug("[tile info add_rms_norm] data type  bfloat16 \n");
        dType = TENSOR_DTYPE_BF16;
    } else if (__is_same(DataType, float)) {
        dType = TENSOR_DTYPE_FLOAT;
    } else {
        p_err("data type error");
        return MEGA_ERROR;
    }
    if (GenerateOutput() == MEGA_ERROR) {
        p_err("add_rms_norm GenerateOutput ERROR!");
        return MEGA_ERROR;
    }
    if (Mega::AddRmsNormTiling(InputX1_device, InputX2_device, weight_, OpOutput_[1], OpOutput_[0], OpOutput_[2],
                               xShape, gammaShape, epsilon, add_rms_norm_args, dType)) {
        p_err("Tiling fault!");
        return MEGA_ERROR;
    }
//    p_debug("[tile info add_rms_norm] numRow %d\n"
//            "[tile info add_rms_norm] numCol %d\n"
//            "[tile info add_rms_norm] blockFactor %d\n"
//            "[tile info add_rms_norm] rowFactor %d\n"
//            "[tile info add_rms_norm] ubFactor %d\n"
//            "[tile info add_rms_norm] epsilon %.4f\n"
//            "[tile info add_rms_norm] avgFactor %.4f\n"
//            "[tile info add_rms_norm] tilingkey %d\n",
//            add_rms_norm_args->numRow, add_rms_norm_args->numCol, add_rms_norm_args->blockFactor,
//            add_rms_norm_args->rowFactor, add_rms_norm_args->ubFactor, add_rms_norm_args->epsilon,
//            add_rms_norm_args->avgFactor, add_rms_norm_args->tilingkey);
    auto inputGammaNode = std::make_shared<InputNode>(layerId, weight_, std::vector<int>{int(gammaShape.info[0])});

    std::string op_path = "add_rms_norm_op";
    auto AddRmsNormNode = std::make_shared<OpNode>(layerId,
        OpOutput_, isTile_ ? OpType::AddRMSNorm : OpType::UNKNOWN, std::vector<void *>{OpInput_[0]},
        std::vector<std::vector<int>>{{int(xShape.info[0]), int(xShape.info[1])},
                                      {int(xShape.info[0]), int(xShape.info[1])},
                                      {int(xShape.info[0])}},
        int((xShape.info[0] + add_rms_norm_args->blockFactor - 1) / add_rms_norm_args->blockFactor),
        // std::vector<TileInfo>{TileInfo(std::vector<int>{int(add_rms_norm_args->blockFactor), int(xShape.info[1])}),
                            //   TileInfo(std::vector<int>{int(add_rms_norm_args->blockFactor), int(xShape.info[1])}),
                            //   TileInfo(std::vector<int>{int(add_rms_norm_args->blockFactor)})},
        "add_rms_norm", OpArgs.OpPath[op_path].c_str(), add_rms_norm_args, sizeof(*add_rms_norm_args), 1);

    Converter.addInputNode(inputGammaNode);
    Converter.addOp(AddRmsNormNode);
    return MEGA_OK;
}

template <typename DataType>
Result OpRunnerAddRmsNorm<DataType>::GenerateOutput()
{
    DataType* OutputX_device;
    DataType* OutputY_device;
    float* OutputRstd_device;

    // 分配内存的函数
    auto allocateMemory = [&]() {
        CHECK_ACL(aclrtMalloc((void**) &OutputX_device, InputXSize_, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc((void**) &OutputY_device, InputXSize_, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc((void**) &OutputRstd_device, RstdSize_, ACL_MEM_MALLOC_HUGE_FIRST));
        OpOutput_.push_back(OutputY_device);
        OpOutput_.push_back(OutputX_device);
        OpOutput_.push_back(OutputRstd_device);
    };

    // 检查 LayerWorkSpace_ 是否为空
    if (LayerWorkSpace_ == nullptr) {
        allocateMemory();
        return MEGA_OK;
    }

    auto iter = LayerWorkSpace_->find(name_);
    if (iter == LayerWorkSpace_->end()) {
        allocateMemory();
        LayerWorkSpace_->insert({name_, {OpWorkSpace_, OpOutput_}});
    } else {
        OpWorkSpace_ = iter->second.workSpace_;
        OpOutput_ = iter->second.outputAddr_;
    }

    return MEGA_OK;
}
template <typename DataType>
Result OpRunnerAddRmsNorm <DataType>::Check(){
    std::string dataPath;
    GetCheckResultPath(dataPath, true, OpArgs.ranks, OpArgs.rankId, OpArgs.layerCount);
    p_debug("Data path of op %s for check: %s\n", GetName().c_str(), dataPath.c_str());

    try{
        DUMP_INPUT(input, GetName(), 0, InputXSize_);
        DUMP_INPUT(residual, GetName(), 1, InputXSize_);

        DUMP(output, GetName(), 0, InputXSize_);
    } catch (const std::exception& e) {
        std::cerr << "写入失败：" << e.what() << std::endl;
        return 1;
    }

    return 0;
}
template class OpRunnerAddRmsNorm<bfloat16>;  // 实例化整个类
}
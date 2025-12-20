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
Result OpRunnerSplitRmsNorm<DataType>::Build(OpGraphTileConverter &Converter, uint32_t layerId)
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
                            gammaShape, epsilon, rms_norm_args, 2, xShape.info[1], Offset)) {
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
    auto inputGammaNode = std::make_shared<InputNode>(layerId, weight_, std::vector<int>{int(gammaShape.info[0])});

    std::string op_path = "rms_norm_op";
    auto RmsNormNode = std::make_shared<OpNode>(layerId,
                                                OpOutput_, OpType::RMSNorm, OpInput_,
        std::vector<std::vector<int>>{{int(yShape.info[0]), int(yShape.info[1])}, {int(rstdShape.info[0])}},
        int((yShape.info[0] + rms_norm_args->blockFactor - 1) / rms_norm_args->blockFactor),
        // std::vector<TileInfo>{TileInfo(std::vector<int>{int(rms_norm_args->blockFactor), int(yShape.info[1])}),
                            //   TileInfo({int(rms_norm_args->blockFactor)})},
        "rms_norm_forward", OpArgs.OpPath[op_path].c_str(), rms_norm_args, sizeof(*rms_norm_args), 1);

    Converter.addInputNode(inputGammaNode);

    Converter.addOp(RmsNormNode);

    return 0;
}
template <typename DataType>
Result OpRunnerSplitRmsNorm<DataType>::GenerateOutput()
{
    auto iter = LayerWorkSpace_->find(name_);
    if (iter == LayerWorkSpace_->end()) {
//        std::cout << "OpRunnerSplitRmsNorm GenerateOutput" << std::endl;
        DataType *OutputY_device;
        float *OutputRstd_device;
        CHECK_ACL(aclrtMalloc((void **)&OutputY_device, InputYSize_, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc((void **)&OutputRstd_device, RstdSize_, ACL_MEM_MALLOC_HUGE_FIRST));
        OpOutput_.push_back(OutputY_device);
        OpOutput_.push_back(OutputRstd_device);
        LayerWorkSpace_->insert({name_, {OpWorkSpace_, OpOutput_}});
    } else {
//        std::cout << "OpRunnerSplitRmsNorm GetOutput" << std::endl;
        OpOutput_ = iter->second.outputAddr_;
        OpWorkSpace_ = iter->second.workSpace_;
    }
    return MEGA_OK;
}

template <typename DataType>
Result OpRunnerSplitRmsNorm<DataType>::Check(){
    std::vector<DataType>InputX(OpArgs.num_token * strideQKV);
    std::vector<DataType>InputGamma(stride_);
    std::vector<DataType>OutputY(OpArgs.num_token * stride_);
    std::vector<float>OutputRstd(OpArgs.num_token);
    int sizeX = OpArgs.num_token * strideQKV * sizeof(DataType);
    int sizeGamma = stride_ * sizeof(DataType);
    int sizeY = OpArgs.num_token * stride_ * sizeof(DataType);
    int sizeRstd = OpArgs.num_token * sizeof(float);
    CHECK_ACL(aclrtMemcpy(InputX.data(), sizeX, OpInput_[0], sizeX, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(InputGamma.data(), sizeGamma, OpInput_[1], sizeGamma, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(OutputY.data(), sizeY, OpOutput_[0], sizeY, ACL_MEMCPY_DEVICE_TO_HOST));  
    CHECK_ACL(aclrtMemcpy(OutputRstd.data(), sizeRstd, OpOutput_[1], sizeRstd, ACL_MEMCPY_DEVICE_TO_HOST));    
    const float eps = 1.0f / 256;
    const float epsilon = 1e-6;
    auto Eql = [=](const float a, const float b){
        return fabs(a-b) < fabs(a*eps) || fabs(a-b) < 1e-6;
    };
    for(int i=0; i<OpArgs.num_token; ++i){
        float sum=0;
        for(int j=0; j<stride_; ++j){
            uint64_t Off=i * strideQKV + j + Offset;
            sum+=(float)InputX[Off] * (float)InputX[Off];
        }
        sum = sum / stride_ + epsilon;
        sum = 1.0f / sqrt(sum);
        if(!Eql(sum, OutputRstd[i])){
            p_debug("[rms_norm OutputRstd wrong!!]\n");
            p_debug("row = %d , Rstd_out calc wrong! Rstd_out = %.6f, Real_Rstd = %.6f\n",
                    i,
                    (float)OutputRstd[i],
                    sum);
            return 1;
        }
        for(int j=0; j<stride_; ++j){
            uint64_t Off=i * strideQKV + j + Offset;
            float cur = (float)InputX[Off] * sum * (float)InputGamma[j];
            if(!Eql(cur, (float)OutputY[i * stride_ + j])){
                p_debug("[rms_norm OutputY wrong!!]\n");
                p_debug("row = %d , col = %d , Y_out calc wrong! Y_out = %.6f, Real_Y = %.6f , diff = %.6f\n"
                        "InputX = %.6f , InputGamma = %.6f , Rstd = %.6f\n",
                        i,
                        j,
                        (float)OutputY[i * stride_ + j],
                        cur,
                        fabs(cur - (float)OutputY[i * stride_ + j]),
                        (float)InputX[Off],
                        (float)InputGamma[Off],
                        sum);
                return 1;
            }
        }
    }
    return 0;
}
template class OpRunnerSplitRmsNorm<bfloat16>;  // 实例化整个类
}
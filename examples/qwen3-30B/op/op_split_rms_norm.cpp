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
#include <stdexcept>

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
 
    Mega::TilingTensor xShape, gammaShape, yShape, rstdShape;
 
    //目前设置的向量的dim是GAMMADIM=2，有XDIM-GAMMADIM个向量
    // {5120, 128, 1}
    xShape = Mega::TilingTensor(3, {num_token, strideSplit/stride_, stride_}); 
    gammaShape = Mega::TilingTensor(1, {stride_}); //128
    yShape = Mega::TilingTensor(3, {num_token, strideSplit/stride_, stride_}); 
    rstdShape = Mega::TilingTensor(2, {num_token, strideSplit/stride_}); 
 
    const float epsilon = 1e-6;
 
    InputYSize_ = yShape.GetNumel() * sizeof(DataType);
    RstdSize_ = rstdShape.GetNumel() * sizeof(float);
    GenerateOutput();
 
    auto rms_norm_args = (Mega::RmsNormForwardTilingData *)malloc(sizeof(Mega::RmsNormForwardTilingData));
 
 
    if (Mega::RmsNormTiling((void *)((DataType *)OpInput_[0] + Offset), OpInput_[1], OpOutput_[0], OpOutput_[1], xShape,
                            gammaShape, epsilon, rms_norm_args, 2, strideQKV, Offset, strideSplit/stride_)) {
        p_err("RmsNormTiling Tiling fault!");
        return MEGA_ERROR;
    }
//    p_debug("[tile info rms_norm] numRow %d\n"
//            "[tile info rms_norm] numCol %d\n"
//            "[tile info rms_norm] stride %d\n"
//            "[tile info rms_norm] blockFactor %d\n"
//            "[tile info rms_norm] rowFactor %d\n"
//            "[tile info rms_norm] ubFactor %d\n"
//            "[tile info rms_norm] epsilon %.4f\n"
//            "[tile info rms_norm] avgFactor %.4f\n"
//            "[tile info rms_norm] tilingkey %d\n",
//            rms_norm_args->numRow, rms_norm_args->numCol, rms_norm_args->stride, rms_norm_args->blockFactor,
//            rms_norm_args->rowFactor, rms_norm_args->ubFactor, rms_norm_args->epsilon, rms_norm_args->avgFactor,
//            rms_norm_args->tilingkey);
    //InputGamma
    auto inputGammaNode = std::make_shared<InputNode>(layerId, weight_, std::vector<int>{int(gammaShape.info[0])});
 
    std::shared_ptr<OpNode>RmsNormNode;
 
    std::string op_path = "rms_norm_op";
    RmsNormNode = std::make_shared<OpNode>(layerId,
                                            OpOutput_, OpType::RMSNorm, OpInput_,
    std::vector<std::vector<int>>{std::vector<int>(yShape.info.begin(), yShape.info.end()), 
    std::vector<int>(rstdShape.info.begin(), rstdShape.info.end())},
    int((yShape.GetNumel() / gammaShape.GetNumel() + rms_norm_args->blockFactor - 1) / rms_norm_args->blockFactor),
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
        DataType *OutputY_device;
        float *OutputRstd_device;
        CHECK_ACL(aclrtMalloc((void **)&OutputY_device, InputYSize_, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc((void **)&OutputRstd_device, RstdSize_, ACL_MEM_MALLOC_HUGE_FIRST));
        OpOutput_.push_back(OutputY_device);
        OpOutput_.push_back(OutputRstd_device);
        LayerWorkSpace_->insert({name_, {OpWorkSpace_, OpOutput_}});
    } else {
        OpOutput_ = iter->second.outputAddr_;
        OpWorkSpace_ = iter->second.workSpace_;
    }
    return MEGA_OK;
}
 
template <typename DataType>
Result OpRunnerSplitRmsNorm<DataType>::Check(){
    uint8_t *InputX, *InputGamma, *OutputY, *OutputRstd;
    int sizeX = OpArgs.num_token * strideQKV * sizeof(DataType);
    int sizeGamma = stride_ * sizeof(DataType);
    int sizeY = OpArgs.num_token * strideSplit * sizeof(DataType);
    int sizeRstd = OpArgs.num_token * strideSplit/stride_ * sizeof(float);

    CHECK_ACL(aclrtMallocHost((void **)(&InputX), sizeX));
    CHECK_ACL(aclrtMallocHost((void **)(&InputGamma), sizeGamma));
    CHECK_ACL(aclrtMallocHost((void **)(&OutputY), sizeY));
    CHECK_ACL(aclrtMallocHost((void **)(&OutputRstd), sizeRstd));

    CHECK_ACL(aclrtMemcpy(InputX, sizeX, OpInput_[0], sizeX, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(InputGamma, sizeGamma, OpInput_[1], sizeGamma, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(OutputY, sizeY, OpOutput_[0], sizeY, ACL_MEMCPY_DEVICE_TO_HOST));  
    CHECK_ACL(aclrtMemcpy(OutputRstd, sizeRstd, OpOutput_[1], sizeRstd, ACL_MEMCPY_DEVICE_TO_HOST));    
    
    std::string dataPath;
    GetCheckResultPath(dataPath);
    p_debug("Data path of op %s for check: %s\n", GetName().c_str(), dataPath.c_str());
    
    std::string input_x_bin_path = dataPath + "input.bin";
    std::string input_weight_path = dataPath + "weight.bin";
    std::string out_put_y_bin = dataPath + "output.bin.bin";
    std::string out_put_rstd = dataPath + "rstd.bin.bin";
 
    try {
        bool write_success_x = WriteFile(input_x_bin_path, InputX, sizeX);
        bool write_success_weight = WriteFile(input_weight_path, InputGamma, sizeGamma);
        bool write_success_y = WriteFile(out_put_y_bin, OutputY, sizeY);
        bool write_success_rstd = WriteFile(out_put_rstd, OutputRstd, sizeRstd);
    } catch (const std::exception& e) {
        std::cerr << "写入失败：" << e.what() << std::endl;
        return 1;
    }
    return 0;
}
template class OpRunnerSplitRmsNorm<bfloat16>;  // 实例化整个类
}
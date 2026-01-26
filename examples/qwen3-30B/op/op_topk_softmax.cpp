//
// Created by j50054405 on 2025/10/29.
//
#include "op_topk_softmax.h"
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

#include "moe_init_routing_tiling.h"
#include "moe_compute_expert_tokens_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include "swiglu_forward_tiling.h"
#include "moe_finalize_routing_v2_tiling.h"
#include "moe_gating_top_k_softmax_tiling.h"
#include "moe_gating_top_k_softmax_tiling_def.h"

#include "helper_funcs.hpp"
#include "prof_utils.h"
#include "fp16_t.h"
#include "bfloat16.h"
using fp16_t = op::fp16_t;
#include "common_type.hpp"
#include "helper_func.hpp"
namespace Mega {
using namespace TileOps;
template <typename DataType>
Result OpRunnerTopkSoftmax<DataType>::Build(OpGraphTileConverter &Converter, uint32_t layerId)
{
    size_t num_tokens = OpArgs.batch_size * OpArgs.seq_len;
    size_t Topk = OpArgs.topk;
    int inputExpertNum = OpArgs.num_expert;

    // prepare data ---- moe_gating_topk_softmax

    void *gate_out = OpInput_[0];
    GenerateOutput();

    MoeGatingTopKSoftmaxPerfTilingData tilingData_topk = DoOpTiling(num_tokens, inputExpertNum, Topk, 98304, 20);
    MoeGatingTopKSoftmaxPerfParamsHost *params_topk =
        (MoeGatingTopKSoftmaxPerfParamsHost *)malloc(sizeof(MoeGatingTopKSoftmaxPerfParamsHost));
    
    std::string dataPath;
    GetCheckResultPath(dataPath, false, OpArgs.ranks, OpArgs.rankId, OpArgs.layerCount);

    // read the golden data
//    size_t size = OpArgs.num_expert * OpArgs.num_token * sizeof(DataType);
//    std::vector<DataType> hostGoldenGateOutput(OpArgs.num_token * OpArgs.num_expert);
//    std::string goldenDataPath = dataPath + "/" + GetName() + "/input.bin";
//    ReadFile(goldenDataPath.c_str(), hostGoldenGateOutput.data(), size);
//
//    // copy the golden data
//    void* deviceGoldenGateOutput;
//    CHECK_ACL(aclrtMalloc(&deviceGoldenGateOutput, size, ACL_MEM_MALLOC_HUGE_FIRST));
//    ACL_CHECK(aclrtMemcpy(deviceGoldenGateOutput, size, hostGoldenGateOutput.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
    
    *params_topk = {gate_out, OpOutput_[0], OpOutput_[1], OpOutput_[2], tilingData_topk};

    //----------------------- moe_gating_topk_softmax

    std::vector<std::vector<int>> outputShapes_topk = {
        {int(num_tokens), int(Topk)}, {int(num_tokens), int(Topk)}, {int(num_tokens), int(Topk)}};

    std::string op_path = "moe_gating_topk_softmax";
    auto moeTopkNode = std::make_shared<OpNode>(layerId,
                                                OpOutput_, OpInput_, outputShapes_topk,
        int((num_tokens + tilingData_topk.blockFormer - 1) / tilingData_topk.blockFormer),
        // std::vector<TileInfo>{TileInfo{int(tilingData_topk.blockFormer), int(Topk)},
        //                       TileInfo{int(tilingData_topk.blockFormer), int(Topk)},
        //                       TileInfo{int(tilingData_topk.blockFormer), int(Topk)}},
        "moe_gating_topk_softmax", OpArgs.OpPath[op_path].c_str(), params_topk, sizeof(*params_topk), 1);


    Converter.addOp(moeTopkNode);

    return 0;
}

template <typename DataType>
Result OpRunnerTopkSoftmax<DataType>::GenerateOutput()
{
    size_t num_tokens = OpArgs.batch_size * OpArgs.seq_len;
    size_t Topk = OpArgs.topk;
    int inputExpertNum = OpArgs.num_expert;
    void *topk_weight_, *expertIdx_, *rowIdx_;

    uint64_t topk_weights_size_ = num_tokens * Topk * sizeof(DataType);
    size_t rowIdx_Size_ = num_tokens * Topk * sizeof(int32_t);
    size_t expertIdx_Size_ = num_tokens * Topk * sizeof(int32_t);

    CHECK_ACL(aclrtMalloc(&topk_weight_, topk_weights_size_, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&rowIdx_, rowIdx_Size_, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&expertIdx_, expertIdx_Size_, ACL_MEM_MALLOC_HUGE_FIRST));
    OpOutput_.push_back(topk_weight_);
    OpOutput_.push_back(expertIdx_);
    OpOutput_.push_back(rowIdx_);
    return MEGA_OK;
}

template <typename DataType>
Result OpRunnerTopkSoftmax<DataType>::Check()
{
    std::string dataPath;
    GetCheckResultPath(dataPath, true, OpArgs.ranks, OpArgs.rankId, OpArgs.layerCount);
    p_debug("Data path of op %s for check: %s\n", GetName().c_str(), dataPath.c_str());

    try {
        // DUMP_INPUT(input, GetName(), 0, OpArgs.num_token * OpArgs.num_expert * sizeof(DataType));
        size_t num_tokens = OpArgs.batch_size * OpArgs.seq_len;
        DUMP(topkWeight, GetName(), 0, num_tokens * OpArgs.topk * sizeof(DataType));
        DUMP(expertIdx, GetName(), 1, num_tokens * OpArgs.topk * sizeof(int32_t));
        DUMP(rowIdx, GetName(), 2, num_tokens * OpArgs.topk * sizeof(int32_t));
    } catch (const std::exception& e) {
        std::cerr << "写入失败：" << e.what() << std::endl;
        return 1;
    }

    return 0;
}
template class OpRunnerTopkSoftmax<bfloat16>; // 实例化整个类
}
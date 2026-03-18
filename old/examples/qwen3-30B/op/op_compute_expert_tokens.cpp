//
// Created by j50054405 on 2025/10/29.
//
#include "op_compute_expert_tokens.h"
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
Result OpRunnerComputeExpertTokens<DataType>::Build(OpGraphTileConverter &Converter, uint32_t layerId)
{
    size_t num_tokens = OpArgs.batch_size * OpArgs.seq_len;
    size_t Topk = OpArgs.topk;
    int64_t M = num_tokens * Topk;
    inputExpertNum_ = OpArgs.num_expert;

    // prepare input data ---- moe_compute_expert_tokens
//    void *workSpace;
//    void *output;

    //CHECK_ACL(aclrtMalloc(&output, inputExpertNum * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    // prepare args for op and pass to opHandle
    if(tilingData_ == nullptr) {
        MoeComputeExpertTokensTilingData tilingData_computeToken_;
        std::vector <int64_t> inShape_computeToken{M};
#ifdef ENABLE_PLATFORM_A3
        uint32_t aiCoreCount = 24;
#else
        uint32_t aiCoreCount = 20;
#endif
        Tiling4MoeComputeExpertTokens(inShape_computeToken, inputExpertNum_, tilingData_computeToken_, aiCoreCount);
        userWorkspaceSize_ = tilingData_computeToken_.userWorkspaceSize;
        GenerateOutput();
        tilingData_computeToken_.outData = OpOutput_[0];
//    CHECK_ACL(aclrtMalloc(&workSpace,  * sizeof(uint32_t),
//                          ACL_MEM_MALLOC_HUGE_FIRST));
        tilingData_computeToken_.ws = OpWorkSpace_[0];
        tilingData_computeToken_.inData = OpInput_[0];

        MoeComputeExpertTokensTilingData *tilingData_computeToken =
            (MoeComputeExpertTokensTilingData *) malloc(sizeof(MoeComputeExpertTokensTilingData));
        *tilingData_computeToken = tilingData_computeToken_;
        tilingData_ = tilingData_computeToken;
    }
    MoeComputeExpertTokensTilingData *tilingData_computeToken = (MoeComputeExpertTokensTilingData *)tilingData_;

    //----------------------- moe_compute_expert_tokens node

    std::string op_path = "moe_compute_expert_tokens";
    auto moeComputeExpertTokensNode = std::make_shared<OpNode>(layerId,
                                                               std::vector<void *>{tilingData_computeToken->outData},
        std::vector<void *>{tilingData_computeToken->inData},
        std::vector<std::vector<int>>{std::vector<int>{inputExpertNum_}},
        int(tilingData_computeToken->usedCoreNumBefore),
        // std::vector<TileInfo>{TileInfo{{inputExpertNum / int(tilingData_computeToken->usedCoreNumBefore)}}},
        "moe_compute_expert_tokens", OpArgs.OpPath[op_path].c_str(), tilingData_computeToken,
        sizeof(*tilingData_computeToken), 1);

    Converter.addOp(moeComputeExpertTokensNode);

//    OpOutput_.push_back(tilingData_computeToken_.outData);
    return 0;
}

template <typename DataType>
Result OpRunnerComputeExpertTokens<DataType>::GenerateOutput()
{
    auto iter = LayerWorkSpace_->find(name_);
    if (iter == LayerWorkSpace_->end()) {
//        std::cout << "OpRunnerComputeExpertTokens GenerateOutput" << std::endl;
        void *workSpace;
        void *output;
        CHECK_ACL(aclrtMalloc(&output, inputExpertNum_ * sizeof(uint32_t), ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&workSpace, userWorkspaceSize_ * sizeof(uint32_t),ACL_MEM_MALLOC_HUGE_FIRST));
        OpOutput_.push_back(output);
        OpWorkSpace_.push_back(workSpace);
        LayerWorkSpace_->insert({name_, {OpWorkSpace_, OpOutput_}});
    } else {
//        std::cout << "OpRunnerComputeExpertTokens GetOutput" << std::endl;
        OpWorkSpace_ = iter->second.workSpace_;
        OpOutput_ = iter->second.outputAddr_;
    }
    return 0;
}

template <typename DataType>
Result OpRunnerComputeExpertTokens<DataType>::Check(){
    std::string dataPath;
    GetCheckResultPath(dataPath, true, OpArgs.ranks, OpArgs.rankId, OpArgs.layerCount);
    p_debug("Data path of op %s for check: %s\n", GetName().c_str(), dataPath.c_str());

    try{
        DUMP(expert_tokens, GetName(), 0, OpArgs.num_expert * sizeof(uint32_t));
    } catch (const std::exception& e) {
        std::cerr << "写入失败：" << e.what() << std::endl;
        return 1;
    }
    return 0;
}
template class OpRunnerComputeExpertTokens<bfloat16>; // 实例化整个类
}
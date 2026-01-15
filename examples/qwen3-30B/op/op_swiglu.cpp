//
// Created by j50054405 on 2025/10/29.
//
#include "op_swiglu.h"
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
Result OpRunnerSwiglu::Build(OpGraphTileConverter& Converter, uint32_t layerId)
{
    size_t Num_rows = OpArgs.num_token;
    size_t Topk = OpArgs.topk;
    uint64_t expert_weight_dim = OpArgs.expert_weight_dim * 2 / OpArgs.ranks;
    size_t active_rows = OpArgs.active_rows;
    uint64_t real_row = std::min(Num_rows, active_rows) * Topk;
    void* upProject = OpInput_[0];
    GenerateOutput();
    void* swigluOut_device = OpOutput_[0];
    SwiGluForwardTilingData tilingData_swiglu_;
    std::vector<int64_t> inShape_swiglu{(int64_t)real_row, (int64_t)expert_weight_dim};
    const uint32_t dataType_swiglu = TENSOR_DTYPE_BF16;

    // mock input
//    void* MockInput;
//    CHECK_ACL(aclrtMalloc(&MockInput, real_row * expert_weight_dim * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
//    std::vector<bfloat16> MockInputHost(real_row * expert_weight_dim);
//    // fill matrix with random values
//    std::string dataPath;
//    GetCheckResultPath(dataPath, false, OpArgs.ranks, OpArgs.rankId, OpArgs.layerCount);
//    dataPath = dataPath + "/" + GetName() + "/input.bin";
//    std::cout << "read dataPath " << dataPath << std::endl;
//    //inline bool ReadFile(const std::string &filePath, void *buffer, size_t bufferSize)
//    ReadFile(dataPath.c_str(), MockInputHost.data(), real_row * expert_weight_dim * sizeof(uint16_t));
//    CHECK_ACL(aclrtMemcpy(MockInput, real_row * expert_weight_dim * sizeof(uint16_t), MockInputHost.data(),
//                          real_row * expert_weight_dim * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
//
//    //mock groupList
//    void* MockGroupList;
//    uint32_t groupSize = 128 * sizeof(int64_t);
//    CHECK_ACL(aclrtMalloc(&MockGroupList, groupSize, ACL_MEM_MALLOC_HUGE_FIRST));
//    std::vector<int64_t> MockGroupListHost(128);
//    // fill matrix with random values
//    std::string dataPathGroupList;
//    GetCheckResultPath(dataPathGroupList, false, OpArgs.ranks, OpArgs.rankId, OpArgs.layerCount);
//    dataPathGroupList = dataPathGroupList + "/" + GetName() + "/expert_tokens.bin";
//    std::cout << "read dataPathGroupList " << dataPathGroupList << std::endl;
//    //inline bool ReadFile(const std::string &filePath, void *buffer, size_t bufferSize)
//    ReadFile(dataPathGroupList, MockGroupListHost.data(), groupSize);
//    CHECK_ACL(aclrtMemcpy(MockGroupList, groupSize, MockGroupListHost.data(), groupSize,
//                          aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
//
//    SwiGluForwardTiling(inShape_swiglu, MockInput, swigluOut_device, MockGroupList, dataType_swiglu, tilingData_swiglu_,
//                        8, -1);

    SwiGluForwardTiling(inShape_swiglu, upProject, swigluOut_device, OpInput_[1], dataType_swiglu, tilingData_swiglu_,
                        8, -1);
    SwiGluForwardTilingData* tilingData_swiglu = (SwiGluForwardTilingData*)malloc(sizeof(SwiGluForwardTilingData));
    *tilingData_swiglu = tilingData_swiglu_;
    std::string op_path = "swiglu_forward";
    auto swigluNode = std::make_shared<OpNode>(
        layerId, std::vector<void*>{tilingData_swiglu->outData}, OpType::SWIGLU, std::vector<void*>{upProject},
        std::vector<std::vector<int>>{{int(real_row), int(expert_weight_dim / 2)}}, OpArgs.num_expert, "swiglu_forward",
        OpArgs.OpPath[op_path].c_str(), tilingData_swiglu, sizeof(*tilingData_swiglu), 1);
    Converter.addOp(swigluNode);
    return 0;
}

Result OpRunnerSwiglu::GenerateOutput()
{
    auto iter = LayerWorkSpace_->find(name_);
    if (iter == LayerWorkSpace_->end()) {
        size_t Num_rows = OpArgs.num_token;
        size_t Topk = OpArgs.topk;
        uint64_t outDim = OpArgs.expert_weight_dim / OpArgs.ranks;
        size_t active_rows = OpArgs.active_rows;
        uint64_t real_row = std::min(Num_rows, active_rows) * Topk;
        void* swigluOut_device;
        std::vector<bfloat16> swigluOut_host(real_row * outDim);
        CHECK_ACL(aclrtMalloc(&swigluOut_device, real_row * outDim * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
        OpOutput_.push_back(swigluOut_device);
        LayerWorkSpace_->insert({name_, {OpWorkSpace_, OpOutput_}});
    } else {
        OpWorkSpace_ = iter->second.workSpace_;
        OpOutput_ = iter->second.outputAddr_;
    }
    return MEGA_OK;
}

Result OpRunnerSwiglu::Check()
{
    std::string dataPath;
    size_t Topk = OpArgs.topk;
    size_t Num_rows = OpArgs.num_token;
    size_t active_rows = OpArgs.active_rows;
    uint64_t outDim = OpArgs.expert_weight_dim / OpArgs.ranks;
    uint64_t real_row = std::min(Num_rows, active_rows) * Topk;
    GetCheckResultPath(dataPath, true, OpArgs.ranks, OpArgs.rankId, OpArgs.layerCount);
    p_debug("Data path of op %s for check: %s\n", GetName().c_str(), dataPath.c_str());

    try {
        DUMP(output, GetName(), 0, real_row * outDim * sizeof(uint16_t));
    } catch (const std::exception& e) {
        std::cerr << "写入失败：" << e.what() << std::endl;
        return 1;
    }
    return 0;
}
}  // namespace Mega
//
// Created by j50054405 on 2025/10/29.
//
#include "op_init_routing.h"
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
bool OpRunnerInitRouting<DataType>::prepare_data(std::vector<uint8_t> &tilingHost, void *xDevice_, void *rowIdxDevice_,
                  void *expertIdxDevice_)
{
    const char *OpName = "moe_init_routing";
    size_t Num_rows = OpArgs.num_token;
    size_t Hidden_size = OpArgs.hidden_size;
    size_t Topk = OpArgs.topk;
    size_t active_rows = OpArgs.active_rows;
    std::vector<MoeInitRoutingTensorShape> Input;
    MoeInitRoutingTensorShape input_x, input_rowIdx, input_expertIdx;
    input_x.DimInfo.push_back(Num_rows), input_x.DimInfo.push_back(Hidden_size);
    input_rowIdx.DimInfo.push_back(Num_rows), input_rowIdx.DimInfo.push_back(Topk);
    input_expertIdx.DimInfo.push_back(Num_rows), input_expertIdx.DimInfo.push_back(Topk);
    Input.push_back(input_x);
    Input.push_back(input_rowIdx);
    Input.push_back(input_expertIdx);

    std::vector<MoeInitRoutingTensorShape> Output;
    MoeInitRoutingTensorShape expanded_activations, expanded_src_to_dst_row, new_expert_for_source_row;
    expanded_activations.DimInfo.push_back(std::min(Num_rows, active_rows) * Topk),
        expanded_activations.DimInfo.push_back(Hidden_size);
    expanded_src_to_dst_row.DimInfo.push_back(Num_rows * Topk);
    new_expert_for_source_row.DimInfo.push_back(Num_rows * Topk);
    Output.push_back(expanded_activations);
    Output.push_back(expanded_src_to_dst_row);
    Output.push_back(new_expert_for_source_row);

    MoeInitRoutingTilingBase tiling_;
    if (tiling_.DoTiling((MoeInitRoutingTilingData *)tilingHost.data(), OpName, active_rows, Input, Output) ==
        TilingStatus::TILING_FAILED)
        puts("tiling failed");
    auto tiling = (MoeInitRoutingTilingData *)tilingHost.data();

    size_t num_rows = tiling->n;
    size_t k = tiling->k;
    size_t cols = tiling->cols;
    size_t out_row = num_rows > active_rows ? active_rows : num_rows;

    expandedX_FileSize = out_row * k * cols * sizeof(bfloat16);
    expandedRowIdx_FileSize = num_rows * k * sizeof(int32_t);
    expandedExpertIdx_FileSize = num_rows * k * sizeof(int32_t);
    workspace_FileSize = tiling_.GetUserWorkspace();
    GenerateOutput();

    tiling->x = xDevice_;
    tiling->rowIdx = rowIdxDevice_;
    tiling->expertIdx = expertIdxDevice_;

    tiling->expandedX = OpOutput_[0];

    tiling->expandedRowIdx = OpOutput_[1];

    tiling->expandedExpertIdx = OpOutput_[2];

    tiling->workspace = OpWorkSpace_[0];

    tiling->assist = OpWorkSpace_[1];

    return true;
}
template <typename DataType>
Result OpRunnerInitRouting<DataType>::Build(OpGraphTileConverter &Converter, uint32_t layerId)
{
    // prepare data ---- moe_init_routing
    int active_rows = OpArgs.active_rows;

    void *hidden_states = OpInput_[0];
    void *rowIdx_ = OpInput_[1];
    void *expertIdx_ = OpInput_[2];

    if (tilingData_ == nullptr) {
        std::vector <uint8_t> tilingInfo(sizeof(MoeInitRoutingTilingData));
        prepare_data(tilingInfo, hidden_states, rowIdx_, expertIdx_);

        auto routing_args = (MoeInitRoutingTilingData *) malloc(sizeof(MoeInitRoutingTilingData));
        memcpy(routing_args, tilingInfo.data(), tilingInfo.size());
        tilingData_ = routing_args;
    }
    MoeInitRoutingTilingData *routing_args = (MoeInitRoutingTilingData *)tilingData_;
    std::string op_path = "moe_init_routing";
    auto InitRoutingNode = std::make_shared<OpNode>(layerId,
                                                    OpOutput_,
        std::vector<void *>{routing_args->x, routing_args->rowIdx, routing_args->expertIdx},
        std::vector<std::vector<int>>{
            {int(std::min(int(active_rows), int(routing_args->n)) * routing_args->k), int(routing_args->cols)},
            {int(routing_args->n * routing_args->k)},
            {int(routing_args->n * routing_args->k)}},
        0,
        // std::vector<TileInfo>{TileInfo({}), TileInfo({}), TileInfo({})},
        "moe_init_routing", OpArgs.OpPath[op_path].c_str(),
        routing_args, sizeof(MoeInitRoutingTilingData), 1);
    InitRoutingNode->opType = OpType::MoeInitRouting;

    Converter.addOp(InitRoutingNode);

    return 0;
}

template <typename DataType>
Result OpRunnerInitRouting<DataType>::GenerateOutput()
{
    auto iter = LayerWorkSpace_->find(name_);
    if (iter == LayerWorkSpace_->end()) {
        void *expandedXDevice;
        CHECK_ACL(aclrtMalloc(&expandedXDevice, expandedX_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));

        // output: expandedRowIdx
        void *expandedRowIdxDevice;
        CHECK_ACL(aclrtMalloc(&expandedRowIdxDevice, expandedRowIdx_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));

        // output: expandedExpertIdx
        void *expandedExpertIdxDevice;
        CHECK_ACL(aclrtMalloc(&expandedExpertIdxDevice, expandedExpertIdx_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));

        // workspace
        void *workspaceDevice;
        CHECK_ACL(aclrtMalloc(&workspaceDevice, workspace_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));

        void *assistDevice;
        size_t assistSize = assist.size() * sizeof(int32_t);
        CHECK_ACL(aclrtMalloc(&assistDevice, assistSize, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(assistDevice, assistSize, assist.data(), assistSize, ACL_MEMCPY_HOST_TO_DEVICE));
        OpOutput_.push_back(expandedXDevice);
        OpOutput_.push_back(expandedRowIdxDevice);
        OpOutput_.push_back(expandedExpertIdxDevice);
        OpWorkSpace_.push_back(workspaceDevice);
        OpWorkSpace_.push_back(assistDevice);
        LayerWorkSpace_->insert({name_, {OpWorkSpace_, OpOutput_}});
    } else {
        OpWorkSpace_ = iter->second.workSpace_;
        OpOutput_ = iter->second.outputAddr_;
    }
    return MEGA_OK;
}

template <typename DataType>
Result OpRunnerInitRouting<DataType>::Check()
{
    std::string dataPath;
    GetCheckResultPath(dataPath, true, OpArgs.ranks, OpArgs.rankId, OpArgs.layerCount);
    p_debug("Data path of op %s for check: %s\n", GetName().c_str(), dataPath.c_str());

    try{
        DUMP(output, GetName(), 0, OpArgs.num_token * OpArgs.topk * OpArgs.hidden_size * sizeof(DataType));
        DUMP(expanded_row_idx, GetName(), 1, OpArgs.num_token * OpArgs.topk * sizeof(int32_t));
        DUMP(expanded_expert_idx, GetName(), 2, OpArgs.num_token * OpArgs.topk * sizeof(int32_t));
    } catch (const std::exception& e) {
        std::cerr << "写入失败：" << e.what() << std::endl;
        return 1;
    }

    return 0;
}
template class OpRunnerInitRouting<bfloat16>; // 实例化整个类
}
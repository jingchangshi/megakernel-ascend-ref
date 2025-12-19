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
bool OpRunnerInitRouting::prepare_data(std::vector<uint8_t> &tilingHost, void *xDevice_, void *rowIdxDevice_,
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

    // output: expandedRowIdx
//    void *expandedRowIdxDevice;
//    CHECK_ACL(aclrtMalloc(&expandedRowIdxDevice, expandedRowIdx_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    tiling->expandedRowIdx = OpOutput_[1];

    // output: expandedExpertIdx
//    void *expandedExpertIdxDevice;
//    CHECK_ACL(aclrtMalloc(&expandedExpertIdxDevice, expandedExpertIdx_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    tiling->expandedExpertIdx = OpOutput_[2];

    // workspace
//    void *workspaceDevice;
//    CHECK_ACL(aclrtMalloc(&workspaceDevice, workspace_FileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    tiling->workspace = OpWorkSpace_[0];

//    void *assistDevice;
//    size_t assistSize = assist.size() * sizeof(int32_t);
//    CHECK_ACL(aclrtMalloc(&assistDevice, assistSize, ACL_MEM_MALLOC_HUGE_FIRST));
//    CHECK_ACL(aclrtMemcpy(assistDevice, assistSize, assist.data(), assistSize, ACL_MEMCPY_HOST_TO_DEVICE));
    tiling->assist = OpWorkSpace_[1];

    return true;
}
Result OpRunnerInitRouting::Build(OpGraphTileConverter &Converter, uint32_t layerId)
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
//    print_tiling(routing_args);

    //----------------------- moe_init_routing node
//    auto inputXNode =
//        std::make_shared<InputNode>(routing_args->x, std::vector<int>{int(routing_args->n), int(routing_args->cols)});
//    auto inputRowIdxNode =
//        std::make_shared<InputNode>(routing_args->rowIdx, std::vector<int>{int(routing_args->n), int(routing_args->k)});
//    auto inputExpertIdxNode = std::make_shared<InputNode>(routing_args->expertIdx,
//                                                          std::vector<int>{int(routing_args->n), int(routing_args->k)});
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

//    OpOutput_.push_back(routing_args->expandedX);
//    OpOutput_.push_back(routing_args->expandedRowIdx);
//    OpOutput_.push_back(routing_args->expandedExpertIdx);
    return 0;
}

Result OpRunnerInitRouting::GenerateOutput()
{
    // void *InputX2_device;
    auto iter = LayerWorkSpace_->find(name_);
    if (iter == LayerWorkSpace_->end()) {
//        std::cout << "OpRunnerInitRouting GenerateOutput" << std::endl;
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
//        std::cout << "OpRunnerInitRouting GetOutput" << std::endl;
        OpWorkSpace_ = iter->second.workSpace_;
        OpOutput_ = iter->second.outputAddr_;
    }
    return MEGA_OK;
}

    Result OpRunnerInitRouting::Check(){
        int num_rows = OpArgs.num_token;
        int topk = OpArgs.topk;
        int active_rows = OpArgs.active_rows;
        int hidden_size = OpArgs.hidden_size;
        int real_rows = (num_rows < active_rows ? num_rows : active_rows) * topk;

        std::vector<bfloat16>InputX(num_rows * hidden_size);
        std::vector<uint32_t>rowIdx(num_rows * topk);
        std::vector<uint32_t>expertIdx(num_rows * topk);

        std::vector<bfloat16>expandedX(real_rows * hidden_size);
        std::vector<uint32_t>expandedRowIdx(num_rows * topk);
        std::vector<uint32_t>expandedExpertIdx(num_rows * topk);

        uint64_t InputXSize = num_rows * hidden_size * sizeof(bfloat16);
        uint64_t expandedXSize = real_rows * hidden_size * sizeof(bfloat16);
        uint64_t IdxSize = num_rows * topk * sizeof(uint32_t);

        CHECK_ACL(aclrtMemcpy(InputX.data(), InputXSize, OpInput_[0], InputXSize, ACL_MEMCPY_DEVICE_TO_HOST));
        CHECK_ACL(aclrtMemcpy(rowIdx.data(), IdxSize, OpInput_[1], IdxSize, ACL_MEMCPY_DEVICE_TO_HOST));
        CHECK_ACL(aclrtMemcpy(expertIdx.data(), IdxSize, OpInput_[2], IdxSize, ACL_MEMCPY_DEVICE_TO_HOST));
        CHECK_ACL(aclrtMemcpy(expandedX.data(), expandedXSize, OpOutput_[0], expandedXSize, ACL_MEMCPY_DEVICE_TO_HOST));
        CHECK_ACL(aclrtMemcpy(expandedRowIdx.data(), IdxSize, OpOutput_[1], IdxSize, ACL_MEMCPY_DEVICE_TO_HOST));
        CHECK_ACL(aclrtMemcpy(expandedExpertIdx.data(), IdxSize, OpOutput_[2], IdxSize, ACL_MEMCPY_DEVICE_TO_HOST));

        std::vector<uint32_t> expertIdxIdx(num_rows * topk);
        std::iota(expertIdxIdx.begin(), expertIdxIdx.end(), 0);
        sort(expertIdxIdx.begin(), expertIdxIdx.end(), [&](const uint32_t &a, const uint32_t &b){return expertIdx[a] < expertIdx[b];});
        for(int i=0; i<num_rows * topk; ++i){
            if(expertIdx[expertIdxIdx[i]] != expandedExpertIdx[i]){
                std::cout<<"expandedExpertIdx #"<<i<<": expect "<<expertIdx[expertIdxIdx[i]]<<" , got "<<expandedExpertIdx[i]<<std::endl;
                return 1;
            }
        }

        for(int i=0; i<num_rows * topk; ++i){
            if(expandedRowIdx[rowIdx[expertIdxIdx[i]]] != i){
                std::cout<<"expandedRowIdx #"<<rowIdx[expertIdxIdx[i]]<<": expect "<<i<<" , got "<<expandedRowIdx[rowIdx[expertIdxIdx[i]]]<<std::endl;
                return 2;
            }
        }
        int cnt=0;

        for(int i=0; i<real_rows; ++i){
            int idx = rowIdx[expertIdxIdx[i]] % num_rows;
            for(int j=0; j<hidden_size; ++j){
                if(expandedX[i * hidden_size + j] != InputX[idx * hidden_size + j]){
                    std::cout<<"expandedX #"<<i * hidden_size + j<<": expect "<<InputX[idx * hidden_size + j]<<" , got "<<expandedX[i * hidden_size + j]<<std::endl;
                    if(++cnt >= 50)break;
                }
            }
        }
        return 0;
    }
}
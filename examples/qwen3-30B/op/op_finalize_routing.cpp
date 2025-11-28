//
// Created by j50054405 on 2025/10/29.
//
#include "op_finalize_routing.h"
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
#include "communication.h"
using fp16_t = op::fp16_t;
#include "common_type.hpp"
#include "helper_func.hpp"
namespace Mega {
using namespace TileOps;
Result OpRunnerFinalizeRouting::Build(OpGraphTileConverter &Converter, uint32_t layerId)
{
    size_t Num_rows = OpArgs.num_token;
    size_t Topk = OpArgs.topk;
    size_t Hidden_size = OpArgs.hidden_size;
    size_t active_rows = OpArgs.active_rows;
    int inputExpertNum = OpArgs.num_expert;
    uint64_t real_row = std::min(Num_rows, active_rows) * Topk;

    //-----------------------moe_finalize_routing prepare data

    void *downProject = OpInput_[0];
    void *topk_weight_ = OpInput_[1];
    void *expandedRowIdx = OpInput_[2];
    void *expertIdx = OpInput_[3];

    uint64_t hidden_state_size = Topk * Num_rows * Hidden_size * sizeof(uint16_t);
    uint64_t topk_weights_size = Topk * Num_rows * sizeof(uint16_t);
    uint64_t expanded_row_idx_size = Topk * Num_rows * sizeof(uint32_t);
    uint64_t topk_ids_size = Num_rows * Topk * sizeof(uint32_t);

    out_hidden_state_size_ = Num_rows * Hidden_size * sizeof(uint16_t);
//    std::vector<bfloat16> out_host_hidden_state(Num_rows * Hidden_size);
//    fill_random<bfloat16>(out_host_hidden_state, 0.0f, 0.0f);

    // malloc gm and perform memcpy
    TileOps::MoeFinalizeRoutingV2TilingData tilingData_finalize_;
    tilingData_finalize_.expandedPermutedRows = downProject;

    tilingData_finalize_.scales = topk_weight_;

    tilingData_finalize_.expandedSrcToDstRow = expandedRowIdx;
    tilingData_finalize_.expertForSourceRow = expertIdx;

//    CHECK_ACL(aclrtMalloc(&(tilingData_finalize_.out), out_hidden_state_size, ACL_MEM_MALLOC_HUGE_FIRST));
//    CHECK_ACL(aclrtMemcpy(tilingData_finalize_.out, out_hidden_state_size, out_host_hidden_state.data(),
//                          out_hidden_state_size, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    TileOps::MoeFinalizeRoutingV2InputShapes inputs_MoeFinalize;
    inputs_MoeFinalize.expandedXShape = {
        int(Topk * Num_rows),
        int(Hidden_size)};  // Input, MoeF的FN输出，2D tensor; 数据类型是 FLOAT16、BFLOAT16、FLOAT32
    inputs_MoeFinalize.expandedRowIdxShape = {int(Topk * Num_rows)};         // Input, 1D tensor
    inputs_MoeFinalize.x1OptionalShape = {};                                 // Input, 2D tensor
    inputs_MoeFinalize.x2OptionalShape = {};                                 // Input, 2D tensor
    inputs_MoeFinalize.biasOptionalShape = {};                               // Input, 2D tensor
    inputs_MoeFinalize.scalesOptionalShape = {int(Num_rows), int(Topk)};     // Input, 2D tensor
    inputs_MoeFinalize.expertIdxOptionalShape = {int(Num_rows), int(Topk)};  // Input, 2D tensor
    inputs_MoeFinalize.outShape = {int(Num_rows), int(Hidden_size)};         // Output, out, 2D tensor
    inputs_MoeFinalize.workspaceSizeShape = {0};  // Output, 需要在Device侧申请的workspace大小
    inputs_MoeFinalize.dropPadModeOptional = 0;  //  Input, int64数据类型，表示是否支持丢弃模式，取值范围为0，默认值为0

    int64_t tileNums_MoeFinalize = 20;
    int64_t ubSize_MoeFinalize = 16 * 1024;
    TileOps::DataType dataType_MoeFinalize = TileOps::DataType::BF16;
    TileOps::Tiling4MoeFinalizeRoutingV2(inputs_MoeFinalize, tilingData_finalize_, tileNums_MoeFinalize,
                                         ubSize_MoeFinalize, dataType_MoeFinalize);
    workSpaceSize_ = tilingData_finalize_.workSpaceSize;
    GenerateOutput();
    tilingData_finalize_.out = OpOutput_[0];
    tilingData_finalize_.userWS = OpWorkSpace_[0];


    MoeFinalizeRoutingV2TilingData *tilingData_finalize =
        (MoeFinalizeRoutingV2TilingData *)malloc(sizeof(MoeFinalizeRoutingV2TilingData));
    *tilingData_finalize = tilingData_finalize_;

    // -----------------------moe_finalize_routing node

    auto moeFinalizeRoutingNode = std::make_shared<OpNode>(layerId,
        std::vector<void *>{tilingData_finalize->out},
        std::vector<void *>{tilingData_finalize->expandedPermutedRows, tilingData_finalize->scales,
                            tilingData_finalize->expandedSrcToDstRow, tilingData_finalize->expertForSourceRow},
        std::vector<std::vector<int>>{std::vector<int>{int(Num_rows), int(Hidden_size)}},
        int((Num_rows + tilingData_finalize->normalCoreHandleNum - 1) / tilingData_finalize->normalCoreHandleNum) *
        int((Hidden_size + tilingData_finalize->normalH - 1) / tilingData_finalize->normalH),
        // std::vector<TileInfo>{TileInfo(tilingData_finalize->normalCoreHandleNum, tilingData_finalize->normalH)},
        "moe_finalize_routing_v2", "moe_finalize_routing_demo.o", tilingData_finalize, sizeof(*tilingData_finalize),
        1);  // (2, 1632)

    Converter.addOp(moeFinalizeRoutingNode);
    return 0;
}

Result OpRunnerFinalizeRouting::GenerateOutput()
{
    // void *InputX2_device;
    auto iter = LayerWorkSpace_->find(name_);
    if (iter == LayerWorkSpace_->end()) {
        std::cout << "OpRunnerFinalizeRouting GenerateOutput" << std::endl;
        void* Output_device;
        void* ws_device;
        std::vector<bfloat16> out_host_hidden_state(out_hidden_state_size_ / sizeof(bfloat16));
        fill_random<bfloat16>(out_host_hidden_state, 0.0f, 0.0f);
        if (allocShmem) {
            Output_device = GetShmem(1);
            std::cout << "OpRunnerFinalizeRouting Output_device shmem " << Output_device << std::endl;
        } else {
            CHECK_ACL(aclrtMalloc(&(Output_device), out_hidden_state_size_, ACL_MEM_MALLOC_HUGE_FIRST));
        }
        CHECK_ACL(aclrtMalloc(&ws_device, workSpaceSize_, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(Output_device, out_hidden_state_size_, out_host_hidden_state.data(),
                      out_hidden_state_size_, aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
        OpOutput_.push_back(Output_device);
        OpWorkSpace_.push_back(ws_device);
        LayerWorkSpace_->insert({name_, {OpWorkSpace_, OpOutput_}});
    } else {
        std::cout << "OpRunnerFinalizeRouting GetOutput" << std::endl;
        OpWorkSpace_ = iter->second.workSpace_;
        OpOutput_ = iter->second.outputAddr_;
    }
    return MEGA_OK;
}
Result OpRunnerFinalizeRouting::Check()
{   
    size_t Num_rows = OpArgs.num_token;//1
    size_t Topk = OpArgs.topk; //8
    size_t Hidden_size = OpArgs.hidden_size;//2048
    int inputExpertNum = OpArgs.num_expert;//128
    
    uint64_t hidden_state_size = Topk * Num_rows * Hidden_size * sizeof(uint16_t); //num_Experts*batchSize*cols
    uint64_t topk_weights_size = Topk * Num_rows * sizeof(uint16_t);
    uint64_t expanded_row_idx_size = Topk * Num_rows * sizeof(uint32_t);
    uint64_t topk_ids_size = Num_rows * Topk * sizeof(uint32_t);
 
    uint64_t out_hidden_state_size_ = Num_rows * Hidden_size * sizeof(uint16_t);
 
    std::vector<bfloat16>Hidden_States(hidden_state_size); //这个是第一个
    std::vector<bfloat16>TopK_weight(topk_weights_size); 
    std::vector<uint32_t>Expand_Row(expanded_row_idx_size);
 
    std::vector<bfloat16>output(out_hidden_state_size_);
    std::vector<float>GDoutput(out_hidden_state_size_);
 
    CHECK_ACL(aclrtMemcpy(Hidden_States.data(), hidden_state_size, OpInput_[0], hidden_state_size, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(TopK_weight.data(), topk_weights_size, OpInput_[1], topk_weights_size, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(Expand_Row.data(), expanded_row_idx_size, OpInput_[2], expanded_row_idx_size, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(output.data(), out_hidden_state_size_, OpOutput_[0], out_hidden_state_size_, ACL_MEMCPY_DEVICE_TO_HOST));
    
    for (auto i = 0; i<Topk * Num_rows; ++i){
        uint32_t bs_idx = Expand_Row[i]; //实际的专家数
        uint32_t real_idx = bs_idx/Topk;
        float scale = (float) (TopK_weight[bs_idx]); //这个是对应的内容
        for (auto j = 0; j < Hidden_size; ++j) {
            GDoutput[real_idx*Hidden_size + j] += scale * (float)(Hidden_States[real_idx*Hidden_size + j]);
        }
    }
    const float eps = 1.0f / 256;
    auto Eql = [=](const float a, const float b){
        return fabs(a-b) < fabs(a*eps) || fabs(a-b) < 1e-6;
    };
    for (uint32_t i=0; i<Num_rows*Hidden_size; ++i) {
         if(!Eql((float)GDoutput[i], output[i])){
            if (i%100==0){
                printf("%f, index %d", GDoutput[i],i);
            }
            p_debug("[moe finialize routing v2 Output wrong!!]\n");
            p_debug("bs_index = %d, hidden_idx = %d\n moe finialize routing wrong! Output = %.6f, Real_out should be %.6f, diff = %.6f\n",
                i/Hidden_size,
                i%Hidden_size,
                (float)output[i],
                (float)GDoutput[i],
                fabs((float)GDoutput[i] - (float)output[i])
                );
                return -1;
         }
    }
    return 0;
}
}
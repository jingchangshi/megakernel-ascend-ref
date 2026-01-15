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
    if (tilingData_ == nullptr) {
        TileOps::MoeFinalizeRoutingV2TilingData tilingData_finalize_;
        tilingData_finalize_.expandedPermutedRows = downProject;

        tilingData_finalize_.scales = topk_weight_;

        tilingData_finalize_.expandedSrcToDstRow = expandedRowIdx;
        tilingData_finalize_.expertForSourceRow = expertIdx;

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
            (MoeFinalizeRoutingV2TilingData *) malloc(sizeof(MoeFinalizeRoutingV2TilingData));
        *tilingData_finalize = tilingData_finalize_;
        tilingData_ = tilingData_finalize;
    }
    MoeFinalizeRoutingV2TilingData *tilingData_finalize = (MoeFinalizeRoutingV2TilingData *)tilingData_;
    // -----------------------moe_finalize_routing node

    std::string op_path = "moe_finalize_routing_demo";
    auto moeFinalizeRoutingNode = std::make_shared<OpNode>(layerId,
        std::vector<void *>{tilingData_finalize->out},
//        std::vector<void *>{tilingData_finalize->expandedPermutedRows, tilingData_finalize->scales,
//                            tilingData_finalize->expandedSrcToDstRow, tilingData_finalize->expertForSourceRow},
          /*图优化， 删除非必要代码*/
        std::vector<void *>{tilingData_finalize->expandedPermutedRows},
        std::vector<std::vector<int>>{std::vector<int>{int(Num_rows), int(Hidden_size)}},
        int((Num_rows + tilingData_finalize->normalCoreHandleNum - 1) / tilingData_finalize->normalCoreHandleNum) *
        int((Hidden_size + tilingData_finalize->normalH - 1) / tilingData_finalize->normalH),
        // std::vector<TileInfo>{TileInfo(tilingData_finalize->normalCoreHandleNum, tilingData_finalize->normalH)},
        "moe_finalize_routing_v2", OpArgs.OpPath[op_path].c_str(), tilingData_finalize, sizeof(*tilingData_finalize),
        1);  // (2, 1632)

    Converter.addOp(moeFinalizeRoutingNode);
    return 0;
}

Result OpRunnerFinalizeRouting::GenerateOutput()
{
    // void *InputX2_device;
    auto iter = LayerWorkSpace_->find(name_);
    if (iter == LayerWorkSpace_->end()) {
//        std::cout << "OpRunnerFinalizeRouting GenerateOutput" << std::endl;
        void* Output_device;
        void* ws_device;
        std::vector<bfloat16> out_host_hidden_state(out_hidden_state_size_ / sizeof(bfloat16));
        fill_random<bfloat16>(out_host_hidden_state, 0.0f, 0.0f);
        if (allocShmem) {
            Output_device = AllocShmem();
            //std::cout << "OpRunnerFinalizeRouting Output_device shmem " << Output_device << std::endl;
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
//        std::cout << "OpRunnerFinalizeRouting GetOutput" << std::endl;
        OpWorkSpace_ = iter->second.workSpace_;
        OpOutput_ = iter->second.outputAddr_;
    }
    return MEGA_OK;
}

    Result OpRunnerFinalizeRouting::Check()
    {
        std::string dataPath;
        GetCheckResultPath(dataPath, true, OpArgs.ranks, OpArgs.rankId, OpArgs.layerCount);
        p_debug("Data path of op %s for check: %s\n", GetName().c_str(), dataPath.c_str());
        try{
            DUMP(output, GetName(), 0,  out_hidden_state_size_);
        } catch (const std::exception& e) {
            std::cerr << "写入失败：" << e.what() << std::endl;
            return 1;
        }
        return 0;
    }
}
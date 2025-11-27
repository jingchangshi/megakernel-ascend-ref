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
using bfloat16 = op::bfloat16;
#include "common_type.hpp"
#include "helper_func.hpp"
namespace Mega {
using namespace TileOps;
Result OpRunnerSwiglu::Build(OpGraphTileConverter &Converter, uint32_t layerId)
{
    size_t Num_rows = OpArgs.num_token;
    size_t Topk = OpArgs.topk;
    uint64_t expert_weight_dim = OpArgs.expert_weight_dim / OpArgs.ranks;
    size_t active_rows = OpArgs.active_rows;
    uint64_t real_row = std::min(Num_rows, active_rows) * Topk;

    // --------------------------- swiglu
    void *upProject = OpInput_[0];
    GenerateOutput();
    void *swigluOut_device = OpOutput_[0];
    /*
        M ----> real_row
        N ----> expert_weight_dim
        */

    // prepare args for op and pass to opHandle

    SwiGluForwardTilingData tilingData_swiglu_;
    std::vector<int64_t> inShape_swiglu{(int64_t)real_row, (int64_t)expert_weight_dim};
    const uint32_t dataType_swiglu = TENSOR_DTYPE_BF16;
    SwiGluForwardTiling(inShape_swiglu, upProject, swigluOut_device, OpInput_[1], dataType_swiglu, tilingData_swiglu_, 8,
                        -1);

    SwiGluForwardTilingData *tilingData_swiglu = (SwiGluForwardTilingData *)malloc(sizeof(SwiGluForwardTilingData));
    *tilingData_swiglu = tilingData_swiglu_;

    std::cout << " in addr " << tilingData_swiglu->inData << "\n"
              << " out addr " << tilingData_swiglu->outData << "\n"
              << "tilingData_swiglu.rowLen " << tilingData_swiglu->rowLen << "\n"
              << "tilingData_swiglu.colLen " << tilingData_swiglu->colLen << "\n"
            //   << "tilingData_swiglu.rowLenPerTile " << tilingData_swiglu->rowLenPerTile << "\n"
              << "tilingData_swiglu.colLenPerTile " << tilingData_swiglu->colLenPerTile << "\n"
              << "tilingData_swiglu.tileNumPerLine " << tilingData_swiglu->tileNumPerLine << "\n"
              << "tilingData_swiglu.basicRowLen " << tilingData_swiglu->basicRowLen << "\n"
              << "tilingData_swiglu.basicColLen " << tilingData_swiglu->basicColLen << "\n"
              << "tilingData_swiglu.dataType " << tilingData_swiglu->dataType << "\n"
              << std::endl;

    // -----------------------swiglu node
    auto swigluNode = std::make_shared<OpNode>(layerId,
                                               std::vector<void *>{tilingData_swiglu->outData}, OpType::SWIGLU,
        std::vector<void *>{tilingData_swiglu->inData, OpInput_[1]},
        std::vector<std::vector<int>>{{int(real_row), int(expert_weight_dim / 2)}},
        OpArgs.num_expert,
        // int((real_row + tilingData_swiglu->rowLenPerTile - 1) / tilingData_swiglu->rowLenPerTile) * int((expert_weight_dim / 2 + tilingData_swiglu->colLenPerTile - 1) / tilingData_swiglu->colLenPerTile),
        // std::vector<TileInfo>{TileInfo{int(tilingData_swiglu->rowLenPerTile), int(tilingData_swiglu->colLenPerTile)}},
        "swiglu_forward", "swiglu_forward.o", tilingData_swiglu, sizeof(*tilingData_swiglu), 1);

    Converter.addOp(swigluNode);

//    OpOutput_.push_back(tilingData_swiglu->outData);
    return 0;
}

Result OpRunnerSwiglu::GenerateOutput()
{
    // void *InputX2_device;
    auto iter = LayerWorkSpace_->find(name_);
    if (iter == LayerWorkSpace_->end()) {
        std::cout << "OpRunnerSwiglu GenerateOutput" << std::endl;
        size_t Num_rows = OpArgs.num_token;
        size_t Topk = OpArgs.topk;
        uint64_t expert_weight_dim = OpArgs.expert_weight_dim;
        size_t active_rows = OpArgs.active_rows;
        uint64_t real_row = std::min(Num_rows, active_rows) * Topk;
        void *swigluOut_device;
        std::vector<bfloat16> swigluOut_host(real_row * expert_weight_dim / 2);
        // fill matrix with random values
        fill_random<bfloat16>(swigluOut_host, 0.0f, 0.0f);

        // malloc gm and perform memcpy
        CHECK_ACL(
            aclrtMalloc(&swigluOut_device, real_row * expert_weight_dim * sizeof(uint16_t) / 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(swigluOut_device, real_row * expert_weight_dim * sizeof(uint16_t) / 2, swigluOut_host.data(),
                              real_row * expert_weight_dim * sizeof(uint16_t) / 2,
                              aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
        OpOutput_.push_back(swigluOut_device);
        LayerWorkSpace_->insert({name_, {OpWorkSpace_, OpOutput_}});
    } else {
        std::cout << "OpRunnerSwiglu GetOutput" << std::endl;
        OpWorkSpace_ = iter->second.workSpace_;
        OpOutput_ = iter->second.outputAddr_;
    }
    return MEGA_OK;
}
Result OpRunnerSwiglu::Check(){
    uint64_t real_row = std::min(OpArgs.num_token, OpArgs.active_rows) * OpArgs.topk;
    std::vector<bfloat16>InputX(real_row * OpArgs.expert_weight_dim);
    std::vector<bfloat16>OutputY(real_row * OpArgs.expert_weight_dim/2);
    int size = real_row * OpArgs.expert_weight_dim * sizeof(bfloat16);
    CHECK_ACL(aclrtMemcpy(InputX.data(), size, OpInput_[0], size, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(OutputY.data(), size/2, OpOutput_[0], size/2, ACL_MEMCPY_DEVICE_TO_HOST));
    const float eps = 1.0f / 256;
    const float beta = 1.0f;
    auto Eql = [=](const float a, const float b){
        return fabs(a-b) < fabs(a*eps) || fabs(a-b) < 1e-6;
        };
    int col = OpArgs.expert_weight_dim/2;
    for(int i=0; i<real_row; i++){
        for (int j = 0; j <col ; ++j) {
            uint64_t OffA = i * OpArgs.expert_weight_dim + j;
            uint64_t OffB = i * OpArgs.expert_weight_dim +col + j;
            uint64_t OffC = i * col + j;
            float cur_x = (float)(InputX[OffA])* (1.0f / (1.0f + expf(-beta * (float)(InputX[OffA]))))*(float)(InputX[OffB]);
            float cur_y = (float)(OutputY[OffC]);
            if(!Eql(cur_x, cur_y)){
                p_debug("[swigluForward Output wrong!!]\n");
                p_debug("row = %d , col = %d\nAdd calc wrong! OutputX = %.6f, Real_out should be %.6f, diff = %.6f\n",
                i,
                j,
                cur_y,
                cur_x,
                fabs(cur_y-cur_x));
                return 1;
            }
        }
    }
    return 0;
    }
}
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
Result OpRunnerTopkSoftmax::Build(OpGraphTileConverter &Converter, uint32_t layerId)
{
    size_t Num_rows = OpArgs.num_token;
    size_t Topk = OpArgs.topk;
    int inputExpertNum = OpArgs.num_expert;

    // prepare data ---- moe_gating_topk_softmax

    void *gate_out = OpInput_[0];
    GenerateOutput();

    MoeGatingTopKSoftmaxPerfTilingData tilingData_topk = DoOpTiling(Num_rows, inputExpertNum, Topk, 98304, 20);
    MoeGatingTopKSoftmaxPerfParamsHost *params_topk =
        (MoeGatingTopKSoftmaxPerfParamsHost *)malloc(sizeof(MoeGatingTopKSoftmaxPerfParamsHost));
    *params_topk = {gate_out, OpOutput_[0], OpOutput_[1], OpOutput_[2], tilingData_topk};

    //----------------------- moe_gating_topk_softmax

    std::vector<std::vector<int>> outputShapes_topk = {
        {int(Num_rows), int(Topk)}, {int(Num_rows), int(Topk)}, {int(Num_rows), int(Topk)}};

    std::string op_path = "moe_gating_topk_softmax";
    auto moeTopkNode = std::make_shared<OpNode>(layerId,
                                                OpOutput_, OpInput_, outputShapes_topk,
        int((Num_rows + tilingData_topk.blockFormer - 1) / tilingData_topk.blockFormer),
        // std::vector<TileInfo>{TileInfo{int(tilingData_topk.blockFormer), int(Topk)},
        //                       TileInfo{int(tilingData_topk.blockFormer), int(Topk)},
        //                       TileInfo{int(tilingData_topk.blockFormer), int(Topk)}},
        "moe_gating_topk_softmax", OpArgs.OpPath[op_path].c_str(), params_topk, sizeof(*params_topk), 1);


    Converter.addOp(moeTopkNode);

    return 0;
}

Result OpRunnerTopkSoftmax::GenerateOutput()
{
    size_t Num_rows = OpArgs.num_token;
    size_t Topk = OpArgs.topk;
    int inputExpertNum = OpArgs.num_expert;
    void *topk_weight_, *expertIdx_, *rowIdx_;

    uint64_t topk_weights_size_ = Num_rows * Topk * sizeof(uint16_t);
    size_t rowIdx_Size_ = Num_rows * Topk * sizeof(int32_t);
    size_t expertIdx_Size_ = Num_rows * Topk * sizeof(int32_t);

    CHECK_ACL(aclrtMalloc(&topk_weight_, topk_weights_size_, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&rowIdx_, rowIdx_Size_, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&expertIdx_, expertIdx_Size_, ACL_MEM_MALLOC_HUGE_FIRST));
    OpOutput_.push_back(topk_weight_);
    OpOutput_.push_back(expertIdx_);
    OpOutput_.push_back(rowIdx_);
    return MEGA_OK;
}

    Result OpRunnerTopkSoftmax::Check()
    {
        return 0;
    }
}
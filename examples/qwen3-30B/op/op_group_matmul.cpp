//
// Created by j50054405 on 2025/10/29.
//
#include "op_group_matmul.h"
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
Result OpRunnerGroupMatmul<DataType>::Build(OpGraphTileConverter &Converter, uint32_t layerId)
{
    void *expandedX = OpInput_[0],  *grouplist = OpInput_[1];
    GenerateOutput();
    GroupedMatmulArgs *group_matmul_args = (GroupedMatmulArgs *)malloc(sizeof(GroupedMatmulArgs));
    *group_matmul_args = GroupedMatmulArgs(expandedX, weight_, OpOutput_[0], m_, n_, k_, grouplist, tn_);
    // GroupedMatmulArgs group_matmul_args1{routing_args->expandedX, expertWeight1_device,
    //                      upProject_device, real_row, expert_weight_dim, Hidden_size, tilingData_computeToken.outData};

    //------------------------grouped matmul node
    auto inputExpertWeight1Node =
        std::make_shared<InputNode>(layerId, weight_, std::vector<int>{int(mask_), int(k_), int(n_)});
    int averageRowPerTile = 1;
    // assert(
    //     real_row % inputExpertNum == 0 &&
    //     "Currently, grouped matmul only supports cases where M is evenly divisible by problemCnt."
    // );
    std::vector<void *> inputV;
    if (flag_) {
        inputV = {group_matmul_args->A, group_matmul_args->B, group_matmul_args->groupList};
    } else{
        inputV = {group_matmul_args->A, group_matmul_args->B};
    }

    auto groupedMatmul1Node = std::make_shared<OpNode>(layerId,
                                                       OpOutput_, OpType::GROUPEDMATMUL,
                                                       inputV,
        std::vector<std::vector<int>>{std::vector<int>{int(m_), int(n_)}},
        int(mask_ * ((n_ + tn_ - 1) / tn_)),
        "tiled_grouped_matmul",
        kernelPath_.c_str(), group_matmul_args, sizeof(GroupedMatmulArgs), 0);


    Converter.addInputNode(inputExpertWeight1Node);
    Converter.addOp(groupedMatmul1Node);

    //    OpOutput_.push_back(group_matmul_args->C);
    return 0;
}
template <typename DataType>
Result OpRunnerGroupMatmul<DataType>::GenerateOutput()
{
    // void *InputX2_device;
    auto iter = LayerWorkSpace_->find(name_);
    if (iter == LayerWorkSpace_->end()) {
//        std::cout << "OpRunnerGroupMatmul GenerateOutput" << std::endl;
        void *upProject_device;
        std::vector<bfloat16> upProject_host(m_ * n_);
        // fill matrix with random values
        fill_random<bfloat16>(upProject_host, 0.0f, 0.0f);

        // malloc gm and perform memcpy
        CHECK_ACL(aclrtMalloc(&upProject_device, m_ * n_ * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(upProject_device, m_ * n_  * sizeof(uint16_t), upProject_host.data(), m_ * n_  * sizeof(uint16_t),
                              aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
        OpOutput_.push_back(upProject_device);
        LayerWorkSpace_->insert({name_, {OpWorkSpace_, OpOutput_}});
    } else {
        OpWorkSpace_ = iter->second.workSpace_;
        OpOutput_ = iter->second.outputAddr_;
    }
    return MEGA_OK;
}

template <typename DataType>
Result OpRunnerGroupMatmul<DataType>::Check()
{
    std::string dataPath;
    GetCheckResultPath(dataPath, true, OpArgs.ranks, OpArgs.rankId, OpArgs.layerCount);
    p_debug("Data path of op %s for check: %s\n", GetName().c_str(), dataPath.c_str());        
    try{
        // DUMP_INPUT(input, GetName(), 0, int(std::min(OpArgs.num_token, OpArgs.active_rows) * OpArgs.topk* OpArgs.hidden_size)*sizeof(DataType));
        // DUMP_INPUT(expert_tokens, GetName(), 1,  OpArgs.num_expert*sizeof(uint32_t));
        // DUMP_INPUT(expert_weight, GetName(), 2,  OpArgs.num_expert*sizeof(DataType));
        DUMP(output, GetName(), 0,  m_ * n_* sizeof(DataType));
    } catch (const std::exception& e) {
        std::cerr << "写入失败：" << e.what() << std::endl;
        return 1;
    }
    return 0;

}

template class OpRunnerGroupMatmul<bfloat16>;  // 实例化整个类
}
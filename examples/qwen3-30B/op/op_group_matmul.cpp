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
    void *expandedX = OpInput_[0], *grouplist = OpInput_[1];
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

    auto groupedMatmul1Node = std::make_shared<OpNode>(layerId,
                                                       OpOutput_, OpType::GROUPEDMATMUL,
        std::vector<void *>{group_matmul_args->A, group_matmul_args->B, group_matmul_args->groupList},
        std::vector<std::vector<int>>{std::vector<int>{int(m_), int(n_)}},
        int(mask_ * ((n_ + tn_ - 1) / tn_)),
        // std::vector<TileInfo>{TileInfo{averageRowPerTile, int(n)}}, 
        "tiled_grouped_matmul",
        "tiled_grouped_matmul_op.o", group_matmul_args, sizeof(GroupedMatmulArgs), 0);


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
        std::cout << "OpRunnerGroupMatmul GenerateOutput" << std::endl;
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
        std::cout << "OpRunnerGroupMatmul GetOutput" << std::endl;
        OpWorkSpace_ = iter->second.workSpace_;
        OpOutput_ = iter->second.outputAddr_;
    }
    return MEGA_OK;
}

template <typename DataType>
Result OpRunnerGroupMatmul<DataType>::Check()
{
    std::vector<DataType>A(m_*k_);
    std::vector<DataType>B(k_*n_*mask_);
    std::vector<int32_t> Lgrouplist(mask_); 
    std::vector<float>C(m_*n_);
    std::vector<DataType>Output(m_*n_);
    int sizeX = m_*k_*sizeof(DataType);
    int sizeZ = k_*n_*mask_*sizeof(DataType);
    int sizeY = m_*n_*sizeof(DataType);
    CHECK_ACL(aclrtMemcpy(A.data(), sizeX, OpInput_[0], sizeX, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(B.data(), sizeZ, OpInput_[2], sizeZ, ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(Lgrouplist.data(), mask_*sizeof(int32_t), OpInput_[1], mask_*sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK_ACL(aclrtMemcpy(Output.data(), sizeY, OpOutput_[0], sizeY, ACL_MEMCPY_DEVICE_TO_HOST));
    const float eps = 1.0f / 256;
    size_t inGroupOffsetA = 0;
    size_t inGroupOffsetB = 0;
    size_t inGroupOffsetGolden = 0;
    for (int problemId = 0; problemId < mask_; ++problemId) {
        uint32_t currentM = (problemId == 0) ? Lgrouplist[problemId] : Lgrouplist[problemId] - Lgrouplist[problemId - 1];
        for(int i = 0; i < currentM; ++i){
            for(int j = 0; j < n_; ++j){
                float accumulator = 0.0f;
                for(int kk = 0; kk < k_; ++kk){
                    accumulator += (float)(A[inGroupOffsetA + i * k_ + kk])* (float)(B[inGroupOffsetB + j * k_ + kk]);
                }
                C[inGroupOffsetGolden + i * n_ + j] = accumulator; 
            }
        }
        
        inGroupOffsetA += currentM * k_;
        inGroupOffsetB += k_ * n_;
        inGroupOffsetGolden += currentM * n_;
    }
 
    auto Eql = [=](const float a, const float b){
        return fabs(a-b) < fabs(a*eps) || fabs(a-b) < 1e-6;
    };
    for (uint64_t i = 0; i < m_*n_; ++i) {
       if(!Eql((float)C[i], Output[i])){
            p_debug("[groupmatmul Output wrong!!]\n");
            p_debug("row = %d\n groupmatmul wrong! Output = %.6f, Real_out should be %.6f, diff = %.6f\n"
                        "m = %d , n = %d\n",
                i,
                (float)Output[i],
                (float)C[i],
                fabs((float)Output[i] - (float)C[i]),
                m_,
                n_);
            return -1;
        } 
    }
    return 0;
}
template class OpRunnerGroupMatmul<bfloat16>;  // 实例化整个类
}
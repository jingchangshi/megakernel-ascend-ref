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
Result OpRunnerGroupMatmul::Build(OpGraphTileConverter &Converter)
{
    void *expandedX = OpInput_[0], *grouplist = OpInput_[1];
    void *expertWeight1_device, *upProject_device;
    std::vector<bfloat16> expertWeight1_host(k * n * mask),
        upProject_host(m * n);
    // fill matrix with random values
    fill_random<bfloat16>(expertWeight1_host, 0.01f, 0.01f);
    fill_random<bfloat16>(upProject_host, 0.0f, 0.0f);

    // malloc gm and perform memcpy

    CHECK_ACL(aclrtMalloc(&expertWeight1_device, k * n * mask * sizeof(uint16_t),
                          ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(expertWeight1_device, k * n * mask * sizeof(uint16_t),
                          expertWeight1_host.data(),
                          k * n * mask * sizeof(uint16_t),
                          aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(
        aclrtMalloc(&upProject_device, m * n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(upProject_device, m * n * sizeof(uint16_t), upProject_host.data(),
                          m * n * sizeof(uint16_t), aclrtMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    // prepare args for op and pass to opHandle
    struct GroupedMatmulArgs {
        void *A, *B, *C;
        uint64_t M, N, K;
        void *groupList;

        GroupedMatmulArgs(void *A_, void *B_, void *C_, uint64_t M_, uint64_t N_, uint64_t K_, void *groupList_)
            : A(A_),
              B(B_),
              C(C_),
              M(M_),
              N(N_),
              K(K_),
              groupList(groupList_){}
    };

    GroupedMatmulArgs *group_matmul_args = (GroupedMatmulArgs *)malloc(sizeof(GroupedMatmulArgs));
    *group_matmul_args = GroupedMatmulArgs(expandedX,
                           expertWeight1_device,
                           upProject_device,
                           m,
                           n,
                           k,
                           grouplist);
    // GroupedMatmulArgs group_matmul_args1{routing_args->expandedX, expertWeight1_device,
    //                      upProject_device, real_row, expert_weight_dim, Hidden_size, tilingData_computeToken.outData};


    //------------------------grouped matmul node
    auto inputExpertWeight1Node = std::make_shared<InputNode>(
        expertWeight1_device, std::vector<int>{int(mask), int(k), int(n)});
    int averageRowPerTile = 1;
    // assert(
    //     real_row % inputExpertNum == 0 &&
    //     "Currently, grouped matmul only supports cases where M is evenly divisible by problemCnt."
    // );

    auto groupedMatmul1Node = std::make_shared<OpNode>(
        std::vector<void *>{upProject_device},
        std::vector<void *>{group_matmul_args->A, group_matmul_args->B, group_matmul_args->groupList},
        std::vector<std::vector<int>>{std::vector<int>{int(m), int(n)}},
        std::vector<TileInfo>{TileInfo{averageRowPerTile, int(n)}}, "tiled_grouped_matmul",
        "tiled_grouped_matmul_op.o", group_matmul_args, sizeof(GroupedMatmulArgs), 0);


    Converter.addInputNode(inputExpertWeight1Node);
    Converter.addOp(groupedMatmul1Node);

    OpOutput_.push_back(group_matmul_args->C);
    return 0;
}

    Result OpRunnerGroupMatmul::GenerateOutput()
    {
        return 0;
    }
}
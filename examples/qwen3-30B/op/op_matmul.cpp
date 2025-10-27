//
// Created by x00464572 on 2025/10/27.
//
#include "op_matmul.h"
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
#include "helper_funcs.hpp"
#include "prof_utils.h"
#include "fp16_t.h"
#include "bfloat16.h"
using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;
namespace Mega {
Result OpRunnerMatmul::Build(OpGraphTileConverter &Converter)
{
    // int m = OpArgs.num_token;
    // int n = (OpArgs.num_head + OpArgs.kvHeads * 2) * OpArgs.head_dim;
    // int k = OpArgs.hidden_size;

    int input_mat_size = m * k * sizeof(bfloat16);
    int weight_size = k * n * sizeof(bfloat16);
    int output_size = m * n * sizeof(bfloat16);
    void *input_mat = OpInput[0];
    void *weight_mat, *matmul_output;
    // std::vector<bfloat16> input_mat_host(num_token * num_attn_head * attn_head_dim);
    // fill_random<bfloat16>(input_mat_host, 0.1f, 0.1f);
    std::vector<bfloat16> weight_mat_host(k * n);
    fill_random<bfloat16>(weight_mat_host, 0.01f, 0.01f);

    // CHECK_ACL(aclrtMalloc(&input_mat, input_mat_size, ACL_MEM_MALLOC_HUGE_FIRST));
    // CHECK_ACL(aclrtMemcpy(input_mat, input_mat_size, input_mat_host.data(), input_mat_size, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMalloc(&weight_mat, weight_size, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(weight_mat, weight_size, weight_mat_host.data(), weight_size, ACL_MEMCPY_HOST_TO_DEVICE));

    CHECK_ACL(aclrtMalloc(&matmul_output, output_size, ACL_MEM_MALLOC_HUGE_FIRST));

    struct MatmulArgs{
        void* hidden_states_;
        void* weight_;
        void* output_;
        uint64_t M_, N_, K_;
        uint64_t projTM_, projTN_;

        MatmulArgs(void* hidden_states, void* weight, void* output, uint64_t M, uint64_t N, uint64_t K, uint64_t projTM, uint64_t projTN):hidden_states_(hidden_states), weight_(weight), output_(output), M_(M), N_(N), K_(K), projTM_(projTM), projTN_(projTN) {}
    };
    MatmulArgs *matmul_args = (MatmulArgs*)malloc(sizeof(MatmulArgs));
    /*
    目前：
    input_mat ---- [24,4096]
    weight_mat --- [4096,2048]
    matmul_output --- [24,2048]
    */
    *matmul_args = MatmulArgs(input_mat, weight_mat, matmul_output, m, n, k, 1, 256);

    // auto inputMatNode = std::make_shared<InputNode>(input_mat,
    //                   std::vector<int>{int(num_token), int(num_attn_head * attn_head_dim)});

    auto inputWeightNode = std::make_shared<InputNode>(weight_mat,
                                                       std::vector<int>{int(k), int(n)});

    auto MatmulNode = std::make_shared<OpNode>(std::vector<void*>{matmul_output},
                                               std::vector<void*>{input_mat, weight_mat},
                                               std::vector<std::vector<int>>{std::vector<int>{int(m), int(n)}},
                                               std::vector<TileInfo>{TileInfo{1, 256}},
                                               "tile_up_proj", "tile_up_proj_op.o",
                                               matmul_args, sizeof(*matmul_args), 0);

    // Converter.addInputNode(inputMatNode);
    Converter.addInputNode(inputWeightNode);
    Converter.addOp(MatmulNode);

    OpOutput.push_back(matmul_output);
    return 0;
}
}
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
#include "communication.h"
using fp16_t = op::fp16_t;
using bfloat16 = op::bfloat16;
namespace Mega {
    template <typename DataType>
Result OpRunnerMatmul<DataType>::Build(OpGraphTileConverter &Converter, uint32_t layerId)
{
    // int m = OpArgs.num_token;
    // int n = (OpArgs.num_head + OpArgs.kvHeads * 2) * OpArgs.head_dim;
    // int k = OpArgs.hidden_size;

    int input_mat_size = m * k * sizeof(bfloat16);
    int weight_size = k * n * sizeof(bfloat16);
    int output_size = m * n * sizeof(bfloat16);
    void *input_mat = OpInput_[0];
    GenerateOutput();
    MatmulArgs *matmul_args = (MatmulArgs *)malloc(sizeof(MatmulArgs));
    /*
    目前：
    input_mat ---- [24,4096]
    weight_mat --- [4096,2048]
    matmul_output --- [24,2048]
    */
    *matmul_args = MatmulArgs(input_mat, weight_, OpOutput_[0], m, n, k, tm, tn);

    // auto inputMatNode = std::make_shared<InputNode>(input_mat,
    //                   std::vector<int>{int(num_token), int(num_attn_head * attn_head_dim)});

    auto inputWeightNode = std::make_shared<InputNode>(layerId, weight_, std::vector<int>{int(k), int(n)});

    OpType type = isTileGraph ? OpType::MATMUL : OpType::UNKNOWN;
    auto MatmulNode = std::make_shared<OpNode>(layerId,
                                               OpOutput_, type, OpInput_,
        std::vector<std::vector<int>>{std::vector<int>{int(m), int(n)}},
        ((matmul_args->N_ + matmul_args->projTN_ - 1) / matmul_args->projTN_) *
        ((matmul_args->M_ + matmul_args->projTM_ - 1) / matmul_args->projTM_),
        // std::vector<TileInfo>{TileInfo{1, 256}},
        kernelName_.c_str(), kernelPath_.c_str(), matmul_args, sizeof(*matmul_args), 0);

    // Converter.addInputNode(inputMatNode);
    Converter.addInputNode(inputWeightNode);
    Converter.addOp(MatmulNode);

    return 0;
}
template <typename DataType>
Result OpRunnerMatmul<DataType>::GenerateOutput()
{
    // void *InputX2_device;
    auto iter = LayerWorkSpace_->find(name_);
    if (iter == LayerWorkSpace_->end()) {
//        std::cout << "OpRunnerMatmul GenerateOutput" << std::endl;
        int output_size = m * n * sizeof(DataType);
        void *matmul_output = nullptr;
        if (allocShmem) {
            matmul_output = GetShmem(0);
        } else {
            CHECK_ACL(aclrtMalloc(&matmul_output, output_size, ACL_MEM_MALLOC_HUGE_FIRST));
        }
        OpOutput_.push_back(matmul_output);
        LayerWorkSpace_->insert({name_, {OpWorkSpace_, OpOutput_}});
    } else {
//        std::cout << "OpRunnerMatmul GetOutput" << std::endl;
        OpWorkSpace_ = iter->second.workSpace_;
        OpOutput_ = iter->second.outputAddr_;
    }
    return MEGA_OK;
}

template <typename DataType>
    Result OpRunnerMatmul<DataType>::Check(){
        int input_mat_size = m * k * sizeof(DataType);
        int weight_size = k * n * sizeof(DataType);
        int output_size = m * n * sizeof(DataType);
        std::vector<DataType>hostA(m*k);
        std::vector<DataType>hostB(k*n);
        std::vector<DataType>hostC(m*n);
        CHECK_ACL(aclrtMemcpy(hostA.data(), input_mat_size, OpInput_[0], input_mat_size, ACL_MEMCPY_DEVICE_TO_HOST));
        CHECK_ACL(aclrtMemcpy(hostB.data(), weight_size, OpInput_[1], weight_size, ACL_MEMCPY_DEVICE_TO_HOST));
        CHECK_ACL(aclrtMemcpy(hostC.data(), output_size, OpOutput_[0], output_size, ACL_MEMCPY_DEVICE_TO_HOST));
        
        
        /*bool result = check_gemm_sampled<DataType>(hostA, hostB, hostC, m, n, k);
        if (result == false){
            return 1;
        } */

        return 0;
    }

template class OpRunnerMatmul<bfloat16>;  // 实例化整个类
}
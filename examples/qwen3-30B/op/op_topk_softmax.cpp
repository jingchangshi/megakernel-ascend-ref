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

    auto moeTopkNode = std::make_shared<OpNode>(layerId,
                                                OpOutput_, OpInput_, outputShapes_topk,
        int((Num_rows + tilingData_topk.blockFormer - 1) / tilingData_topk.blockFormer),
        // std::vector<TileInfo>{TileInfo{int(tilingData_topk.blockFormer), int(Topk)},
        //                       TileInfo{int(tilingData_topk.blockFormer), int(Topk)},
        //                       TileInfo{int(tilingData_topk.blockFormer), int(Topk)}},
        "moe_gating_topk_softmax", "moe_gating_topk_softmax.o", params_topk, sizeof(*params_topk), 1);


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
Result OpRunnerTopkSoftmax::Check(){
        size_t Num_rows = OpArgs.num_token; //ROW
        size_t Topk = OpArgs.topk;// 8 
        int inputExpertNum = OpArgs.num_expert;//column
        int64_t output_row = 0;
        std::vector<bfloat16>A(Num_rows*inputExpertNum);
        std::vector<float>B(Num_rows*Topk);
        std::vector<bfloat16>C(Num_rows*Topk);
        int sizeX = Num_rows*inputExpertNum*sizeof(bfloat16);
        int sizeY = Num_rows*Topk*sizeof(bfloat16);
        CHECK_ACL(aclrtMemcpy(A.data(), sizeX, OpInput_[0], sizeX, ACL_MEMCPY_DEVICE_TO_HOST));
        CHECK_ACL(aclrtMemcpy(C.data(), sizeY, OpOutput_[0], sizeY, ACL_MEMCPY_DEVICE_TO_HOST));
        const float eps = 1.0f / 256;
        for (int64_t i = 0; i < Num_rows; ++i) {
            std::vector<float> row_data(inputExpertNum);
            for (int64_t j = 0; j < inputExpertNum; ++j) {
                row_data[j] = (float)(A[i*inputExpertNum+j]);
            }
            // 计算softmax
            float max_val = *std::max_element(row_data.begin(), row_data.end());
            float sum_exp = 0;
            std::vector<float> exp_values(inputExpertNum);
            for (int64_t j = 0; j < inputExpertNum; ++j) {
                exp_values[j] = std::exp(row_data[j] - max_val);
                sum_exp += exp_values[j];
            }
            // 归一化得到softmax概率
            std::vector<float> probs(inputExpertNum);
            for (int64_t j = 0; j < inputExpertNum; ++j) {
                probs[j] = exp_values[j] / sum_exp;
            }
            // 获取top-k值和索引
            std::vector<int32_t> indices(inputExpertNum);
            for (int64_t j = 0; j < inputExpertNum; ++j) {
                indices[j] = j;
            }
            // 使用部分排序获取top-k
            std::partial_sort(indices.begin(), indices.begin() + Topk, indices.end(),
                            [&](int32_t a, int32_t b) { return probs[a] > probs[b]; });
        
            // 4. 提取 Top-k 概率，并计算它们的总和（用于重归一化）
            float topk_sum = 0.0f;
            std::vector<float> topk_probs(Topk); // 临时存储 Top-k 原始概率
            for (int64_t j = 0; j < Topk; ++j) {
                const int32_t expert_id = indices[j];
                topk_probs[j] = probs[expert_id];
                topk_sum += topk_probs[j];
            }
            // 5. 重归一化：Top-k 概率和为 1（处理 topk_sum 过小的情况）
            if (topk_sum < eps) {
                // 极端情况：Top-k 概率和接近 0，填充均匀分布（或 0，根据需求调整）
                for (int64_t j = 0; j < Topk; ++j) {
                    B[i * Topk + j] = 1.0f / Topk;
                }
            } else {
                // 正常重归一化：每个概率 = 原始 Top-k 概率 / Top-k 总和
                for (int64_t j = 0; j < Topk; ++j) {
                    B[i * Topk + j] = topk_probs[j] / topk_sum;
                }
            }
        }
        auto Eql = [=](const float a, const float b){
        return fabs(a-b) < fabs(a*eps) || fabs(a-b) < 1e-6;
        };
        for (uint64_t i = 0; i < Num_rows*Topk; ++i) {
            if(!Eql((float)C[i], B[i])){
                p_debug("[TopK Output wrong!!]\n");
                p_debug("row = %d\n TopK wrong! Output = %.6f, Real_out should be %.6f, diff = %.6f\n"
                            "m = %d , n = %d\n",
                    i,
                    (float)B[i],
                    (float)C[i],
                    fabs((float)B[i] - (float)C[i]));
                return -1;
            } 
        } 
        return 0;
    }
}
//
// Created by x00464572 on 2025/11/3.
//
#include "qwen3_layer.h"
#include "logger.h"

namespace Mega {
template <typename DataType>
Result Qwen3Layer<DataType>::Build(OpGraphTileConverter &Converter, uint32_t layerId)
{
    std::string weightHead = "model.layers." + std::to_string(layerId_) + ".";
    std::string weightName = weightHead + "input_layernorm.weight";
    std::string opName = "addRmsNormPrepareATTNOp";
    auto addRmsNormPrepareATTNOp = std::make_shared<OpRunnerAddRmsNorm<DataType>>(
        opName, HiddenState_, Residual_, weight_[weightName], workSpace_, OpArgs);
    addRmsNormPrepareATTNOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, addRmsNormPrepareATTNOp);

    // qkv_proj
    OpsInputAddr InputQkvProjMatmul{addRmsNormPrepareATTNOp->GetOutput()[0]};
    MatmulArgs qkvProjMatmulArgs(OpArgs.num_token, (OpArgs.num_head + OpArgs.kvHeads * 2) * OpArgs.head_dim,
                                   OpArgs.hidden_size, 256, 256);
    weightName = weightHead + "self_attn.qkv_proj.weight";
    auto qkvProjMatmulOp =
        std::make_shared<OpRunnerMatmul<DataType>>(InputQkvProjMatmul, weight_[weightName], qkvProjMatmulArgs);
    qkvProjMatmulOp->Build(Converter, layerId);
    OpRunners_.emplace("qkvProjMatmulOp", qkvProjMatmulOp);

    OpsInputAddr InputRmsNorm{qkvProjMatmulOp->GetOutput()[0]};
    weightName = weightHead + "self_attn.q_norm.weight";
    opName = "splitRmsNormQOp";
    auto splitRmsNormQOp = std::make_shared<OpRunnerSplitRmsNorm<DataType>>(opName, InputRmsNorm, weight_[weightName],
                                                                            workSpace_, OpArgs, 0, 5120, 4096);
    splitRmsNormQOp->Build(Converter, layerId);
    OpRunners_.emplace("splitRmsNormQOp", splitRmsNormQOp);

    weightName = weightHead + "self_attn.k_norm.weight";
    opName = "splitRmsNormKOp";
    auto splitRmsNormKOp = std::make_shared<OpRunnerSplitRmsNorm<DataType>>(opName, InputRmsNorm, weight_[weightName],
                                                                            workSpace_, OpArgs, 4096, 5120, 512);
    splitRmsNormKOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, splitRmsNormKOp);
    //Ops_Runner_Split_RmsNorm(Converter, InputRmsNorm, OutputRmsNormK, OpArgs, 4096, 5120, 512);

    //attn
    OpsInputAddr InputRope{splitRmsNormQOp->GetOutput()[0], splitRmsNormKOp->GetOutput()[0], positionId_, cosSinCache_};
    auto ropeOp = std::make_shared<OpRunnerRope>(InputRope, OpArgs);
    ropeOp->Build(Converter, layerId);
    OpRunners_.emplace("ropeOp", ropeOp);

    OpsInputAddr InputReshape{ropeOp->GetOutput()[1], qkvProjMatmulOp->GetOutput()[0], KCache_, VCache_,
                              KVSlotMapping_};
    auto reshapeOp = std::make_shared<OpRunnerReshapeCache>(InputReshape, OpArgs);
    reshapeOp->Build(Converter, layerId);
    OpRunners_.emplace("reshapeOp", reshapeOp);

    OpsInputAddr InputFai{ropeOp->GetOutput()[0], reshapeOp->GetOutput()[0], reshapeOp->GetOutput()[1], FAMask_,
                          KVBlockTable_};
    auto faiOp = std::make_shared<OpRunnerFAI>(InputFai, OpArgs);
    faiOp->Build(Converter, layerId);
    OpRunners_.emplace("faiOp", faiOp);

    // Mega::OpRunnerAttention attentionOp(InputAttn, OpArgs);
    // attentionOp.Build(Converter, layerId);
    //    Ops_Runner_attn(Converter, InputAttn, OutputAttn, OpArgs);

    //prepare_MLP
    OpsInputAddr InputMatmul{faiOp->GetOutput()[0]};
    weightName = weightHead + "self_attn.o_proj.weight";
    MatmulArgs matmulArgs(OpArgs.num_token, OpArgs.hidden_size, OpArgs.num_head * OpArgs.head_dim, 8, 128);
    auto matmulOp = std::make_shared<OpRunnerMatmul<DataType>>(InputMatmul, weight_[weightName], matmulArgs);
    matmulOp->Build(Converter, layerId);
    OpRunners_.emplace("matmulOp", matmulOp);
    //Ops_Runner_Matmul(Converter, InputMatmul, OutputMatmul, OpArgs, OpArgs.num_token, OpArgs.hidden_size, OpArgs.num_head * OpArgs.head_dim);

    weightName = weightHead + "post_attention_layernorm.weight";
    opName = "addRmsNormPrepareMLPOp";
    auto addRmsNormPrepareMLPOp = std::make_shared<OpRunnerAddRmsNorm<bfloat16>>(
        opName, (DataType *)matmulOp->GetOutput()[0], (DataType *)addRmsNormPrepareATTNOp->GetOutput()[1],
        weight_[weightName], workSpace_, OpArgs);
    addRmsNormPrepareMLPOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, addRmsNormPrepareMLPOp);
    //    Ops_Runner_AddRmsNorm(Converter, InputPrepareMLP, OutputPrepareMLP, OpArgs);

    //moe
    OpsInputAddr InputGate{addRmsNormPrepareMLPOp->GetOutput()[0]};
    MatmulArgs gateMatmulArgs(OpArgs.num_token, OpArgs.num_expert, OpArgs.hidden_size, 8, OpArgs.num_expert);
    weightName = weightHead + "mlp.gate.weight";
    auto gateMatmulOp = std::make_shared<OpRunnerMatmul<DataType>>(InputGate, weight_[weightName], gateMatmulArgs);
    gateMatmulOp->Build(Converter, layerId);
    OpRunners_.emplace("gateMatmulOp", gateMatmulOp);

    OpsInputAddr InputTopk{gateMatmulOp->GetOutput()[0]};
    auto topkOp = std::make_shared<OpRunnerTopkSoftmax>(InputTopk, OpArgs);
    topkOp->Build(Converter, layerId);
    OpRunners_.emplace("topkOp", topkOp);

    OpsInputAddr InputInitRouting{addRmsNormPrepareMLPOp->GetOutput()[0], topkOp->GetOutput()[2],
                                  topkOp->GetOutput()[1]};
    auto initRoutingOp = std::make_shared<OpRunnerInitRouting>(InputInitRouting, OpArgs);
    initRoutingOp->Build(Converter, layerId);
    OpRunners_.emplace("initRoutingOp", initRoutingOp);

    OpsInputAddr InputComputeTokens{initRoutingOp->GetOutput()[2]};
    auto computeTokensOp = std::make_shared<OpRunnerComputeExpertTokens>(InputComputeTokens, OpArgs);
    computeTokensOp->Build(Converter, layerId);
    OpRunners_.emplace("computeTokensOp", computeTokensOp);

    OpsInputAddr InputGroupMatmul1{initRoutingOp->GetOutput()[0], computeTokensOp->GetOutput()[0]};
    weightName = weightHead + "mlp.experts.w13_weight";
    GroupedMatmulArgs groupMatmulArgs1(int(std::min(OpArgs.num_token, OpArgs.active_rows) * OpArgs.topk),
                                       OpArgs.expert_weight_dim, OpArgs.hidden_size, 1536);
    auto groupMatmulOp1 =
        std::make_shared<OpRunnerGroupMatmul<DataType>>(InputGroupMatmul1, weight_[weightName], groupMatmulArgs1, OpArgs.num_expert);
    groupMatmulOp1->Build(Converter, layerId);
    OpRunners_.emplace("groupMatmulOp1", groupMatmulOp1);

    OpsInputAddr InputSwiglu{groupMatmulOp1->GetOutput()[0]};
    auto swigluOp = std::make_shared<OpRunnerSwiglu>(InputSwiglu, OpArgs);
    swigluOp->Build(Converter, layerId);
    OpRunners_.emplace("swigluOp", swigluOp);

    OpsInputAddr InputGroupMatmul2{swigluOp->GetOutput()[0], computeTokensOp->GetOutput()[0]};
    weightName = weightHead + "mlp.experts.w2_weight";
    GroupedMatmulArgs groupMatmulArgs2(int(std::min(OpArgs.num_token, OpArgs.active_rows) * OpArgs.topk),
                                       OpArgs.hidden_size, OpArgs.expert_weight_dim / 2, 2048);
    auto groupMatmulOp2 =
        std::make_shared<OpRunnerGroupMatmul<DataType>>(InputGroupMatmul2, weight_[weightName], groupMatmulArgs2, OpArgs.num_expert);
    groupMatmulOp2->Build(Converter, layerId);
    OpRunners_.emplace("groupMatmulOp2", groupMatmulOp2);

    OpsInputAddr InputFinalize{groupMatmulOp2->GetOutput()[0], topkOp->GetOutput()[0], initRoutingOp->GetOutput()[1],
                               topkOp->GetOutput()[1]};
    auto finalizeOp = std::make_shared<OpRunnerFinalizeRouting>(InputFinalize, OpArgs);
    finalizeOp->Build(Converter, layerId);
    OpRunners_.emplace("finalizeOp", finalizeOp);
    OpOutput_ = finalizeOp->GetOutput();
    OpOutput_.push_back(addRmsNormPrepareMLPOp->GetOutput()[1]);
    return MEGA_OK;
}
template <typename DataType>
Result Qwen3Layer<DataType>::GenerateOutput()
{
    return 0;
}
template class Qwen3Layer<bfloat16>;  // 实例化整个类
}

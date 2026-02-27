//
// Created by x00464572 on 2025/11/3.
//
#include "qwen3_layer.h"
#include "logger.h"
#include "op_reduce_scatter.h"
#include "op_allgather.h"
#include "op_allreduce.h"

namespace Mega {
template <typename DataType>
Result Qwen3Layer<DataType>::Build(OpGraphTileConverter& Converter, uint32_t layerId)
{
    std::string weightHead = "model.layers." + std::to_string(layerId_) + ".";
    /**************************************************************************/
    /********************* prepare attn: AddRmsNorm  **************************/
    /**************************************************************************/
    std::string weightName = weightHead + "input_layernorm.weight";
    std::string opName;
    std::shared_ptr<OpRunner> addRmsNormPrepareATTNOp;

    if (layerId == 0) {
        opName = "addRmsNormPrepareATTNOp";
        addRmsNormPrepareATTNOp = std::make_shared<OpRunnerSplitRmsNorm<DataType>>(
            opName, HiddenState_, weight_[weightName], workSpace_, OpArgs, 0, OpArgs.hidden_size, OpArgs.hidden_size,
            OpArgs.hidden_size, 4, false);
        addRmsNormPrepareATTNOp->Build(Converter, layerId);
        OpRunners_.emplace(opName, addRmsNormPrepareATTNOp);
    } else {
        opName = "AddRmsNormPrepareATTNOp";
        addRmsNormPrepareATTNOp = std::make_shared<OpRunnerAddRmsNorm<DataType>>(
            opName, HiddenState_, Residual_, weight_[weightName], nullptr, OpArgs, false);
        addRmsNormPrepareATTNOp->Build(Converter, layerId);
        OpRunners_.emplace(opName, addRmsNormPrepareATTNOp);
        aux_hidden_states = addRmsNormPrepareATTNOp->GetOutput()[1];
    }

    /**************************************************************************/
    /*********************attn: qkv proj matmul********************************/
    /**************************************************************************/

    MatmulArgs qkvProjMatmulArgs(OpArgs.batch_size * OpArgs.seq_len,
                                 (OpArgs.num_head + OpArgs.kvHeads * 2) * OpArgs.head_dim, OpArgs.hidden_size,
                                 OpArgs.batch_size, 128 * OpArgs.seq_len);
    weightName = weightHead + "self_attn.qkv_proj.weight";
    opName = "qkvProjMatmulOp";
    auto qkvProjMatmulOp = std::make_shared<OpRunnerMatmul<DataType>>(
        opName, (DataType*)addRmsNormPrepareATTNOp->GetOutput()[0], weight_[weightName], workSpace_, qkvProjMatmulArgs,
        OpArgs.OpPath["matmul"], "tiled_matmul_qkv", OpArgs, false, true);
    qkvProjMatmulOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, qkvProjMatmulOp);

    /**************************************************************************/
    /*****************************attn: q norm ********************************/
    /**************************************************************************/
    weightName = weightHead + "self_attn.q_norm.weight";
    opName = "splitRmsNormQOp";
    auto splitRmsNormQOp = std::make_shared<OpRunnerSplitRmsNorm<DataType>>(
        opName, (DataType*)qkvProjMatmulOp->GetOutput()[0], weight_[weightName], workSpace_, OpArgs, 0 /* offset */,
        (OpArgs.num_head + OpArgs.kvHeads * 2) * OpArgs.head_dim, OpArgs.num_head * OpArgs.head_dim /*STRIDE */,
        OpArgs.head_dim, 2, true);
    splitRmsNormQOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, splitRmsNormQOp);

    /**************************************************************************/
    /*****************************attn: k norm ********************************/
    /**************************************************************************/
    weightName = weightHead + "self_attn.k_norm.weight";
    opName = "splitRmsNormKOp";
    auto splitRmsNormKOp = std::make_shared<OpRunnerSplitRmsNorm<DataType>>(
        opName, (DataType*)qkvProjMatmulOp->GetOutput()[0], weight_[weightName], workSpace_, OpArgs,
        OpArgs.num_head * OpArgs.head_dim /* offset */, (OpArgs.num_head + OpArgs.kvHeads * 2) * OpArgs.head_dim,
        OpArgs.kvHeads * OpArgs.head_dim, OpArgs.head_dim, 8, true);
    splitRmsNormKOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, splitRmsNormKOp);
    //Ops_Runner_Split_RmsNorm(Converter, InputRmsNorm, OutputRmsNormK, OpArgs, 4096, 5120, 512);

    /**************************************************************************/
    /*****************************attn: rope   ********************************/
    /**************************************************************************/
    opName = "ropeOp";
    OpsInputAddr InputRope{splitRmsNormQOp->GetOutput()[0], (DataType*)splitRmsNormKOp->GetOutput()[0], positionId_,
                           cosSinCache_};
    auto ropeOp = std::make_shared<OpRunnerRope<DataType>>(opName, InputRope, workSpace_, OpArgs);
    ropeOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, ropeOp);

    /**************************************************************************/
    /*************************attn: reshape & cache****************************/
    /**************************************************************************/
    opName = "reshapeOp";
    OpsInputAddr InputReshape{ropeOp->GetOutput()[1], (DataType*)qkvProjMatmulOp->GetOutput()[0], KCache_, VCache_,
                              KVSlotMapping_};
    auto reshapeOp = std::make_shared<OpRunnerReshapeCache<DataType>>(opName, InputReshape, OpArgs);
    reshapeOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, reshapeOp);

    /**************************************************************************/
    /******************************attn: fai  *********************************/
    /**************************************************************************/
    opName = "faiOp";
    OpsInputAddr InputFai{ropeOp->GetOutput()[0],
                          reshapeOp->GetOutput()[0],
                          reshapeOp->GetOutput()[1],
                          FAMask_,
                          KVBlockTable_,
                          KVSeqsLens_};
    auto faiOp = std::make_shared<OpRunnerFAI<DataType>>(opName, InputFai, workSpace_, OpArgs);
    faiOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, faiOp);

    // Mega::OpRunnerAttention attentionOp(InputAttn, OpArgs);
    // attentionOp.Build(Converter, layerId);
    //    Ops_Runner_attn(Converter, InputAttn, OutputAttn, OpArgs);

    /**************************************************************************/
    /************************attn: o_proj matmul  *****************************/
    /**************************************************************************/
    opName = "oProjMatmulOp";
    weightName = weightHead + "self_attn.o_proj.weight";
    MatmulArgs matmulArgs(OpArgs.batch_size * OpArgs.seq_len, OpArgs.hidden_size, OpArgs.num_head * OpArgs.head_dim,
                          (OpArgs.batch_size * OpArgs.seq_len + 1) / 2, 256);
    auto oProjMatmulOp = std::make_shared<OpRunnerMatmul<DataType>>(
        opName, (DataType*)faiOp->GetOutput()[0], weight_[weightName], workSpace_, matmulArgs, OpArgs.OpPath["matmul"],
        "tiled_matmul", OpArgs, OpArgs.ranks > 1, true);
    oProjMatmulOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, oProjMatmulOp);
    //Ops_Runner_Matmul(Converter, InputMatmul, OutputMatmul, OpArgs, OpArgs.num_token, OpArgs.hidden_size, OpArgs.num_head * OpArgs.head_dim);

    /**************************************************************************/
    /*******************************MOE: AllReduce  *************************/
    /**************************************************************************/
    auto addRmsNormPrepareMLPOpInput = (DataType*)oProjMatmulOp->GetOutput()[0];
    if (OpArgs.ranks > 1) {
        opName = "allReduceOp";
        auto allReduceOp = std::make_shared<OpAllReduce<DataType>>(
            opName, (DataType*)oProjMatmulOp->GetOutput()[0], OpArgs.batch_size * OpArgs.seq_len * OpArgs.hidden_size,
            workSpace_, OpArgs);
        allReduceOp->Build(Converter, layerId);
        OpRunners_.emplace(opName, allReduceOp);
        addRmsNormPrepareMLPOpInput = (DataType*)allReduceOp->GetOutput()[0];
    }

    /**************************************************************************/
    /************************prepare MLP: AddRmsNorm  *************************/
    /**************************************************************************/
    opName = "addRmsNormPrepareMLPOp";
    weightName = weightHead + "post_attention_layernorm.weight";
    // 第0层是原始输入，第>1层是addrmsnorm的残差输出
    auto input = layerId == 0 ? HiddenState_ : (DataType*)addRmsNormPrepareATTNOp->GetOutput()[1];
    auto addRmsNormPrepareMLPOp = std::make_shared<OpRunnerAddRmsNorm<DataType>>(
        opName, addRmsNormPrepareMLPOpInput, input, weight_[weightName], workSpace_, OpArgs, false);
    addRmsNormPrepareMLPOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, addRmsNormPrepareMLPOp);
    //    Ops_Runner_AddRmsNorm(Converter, InputPrepareMLP, OutputPrepareMLP, OpArgs);

    /**************************************************************************/
    /*******************************MOE: Gate matmul  *************************/
    /**************************************************************************/
    opName = "gateMatmulOp";
    MatmulArgs gateMatmulArgs(OpArgs.batch_size * OpArgs.seq_len, OpArgs.num_expert, OpArgs.hidden_size,
                              OpArgs.batch_size, OpArgs.num_expert / 4);
    weightName = weightHead + "mlp.gate.weight";
    auto gateMatmulOp = std::make_shared<OpRunnerMatmul<DataType>>(
        opName, (DataType*)addRmsNormPrepareMLPOp->GetOutput()[0], weight_[weightName], workSpace_, gateMatmulArgs,
        OpArgs.OpPath["matmul"], "tiled_matmul_gate", OpArgs, false, false);
    gateMatmulOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, gateMatmulOp);

    /**************************************************************************/
    /*******************************MOE: topk *********************************/
    /**************************************************************************/
    opName = "topkOp";
    OpsInputAddr InputTopk{gateMatmulOp->GetOutput()[0]};
    auto topkOp = std::make_shared<OpRunnerTopkSoftmax<DataType>>(opName, InputTopk, OpArgs);
    topkOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, topkOp);

    /**************************************************************************/
    /***************************MOE: initRouting ******************************/
    /**************************************************************************/
    opName = "initRoutingOp";
    OpsInputAddr InputInitRouting{addRmsNormPrepareMLPOp->GetOutput()[0], topkOp->GetOutput()[2],
                                  topkOp->GetOutput()[1]};
    auto initRoutingOp = std::make_shared<OpRunnerInitRouting<DataType>>(opName, InputInitRouting, workSpace_, OpArgs);
    initRoutingOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, initRoutingOp);

    /**************************************************************************/
    /***********************MOE: ComputeExpertToken ***************************/
    /**************************************************************************/
    opName = "computeTokensOp";
    OpsInputAddr InputComputeTokens{initRoutingOp->GetOutput()[2]};
    auto computeTokensOp =
        std::make_shared<OpRunnerComputeExpertTokens<DataType>>(opName, InputComputeTokens, workSpace_, OpArgs);
    computeTokensOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, computeTokensOp);

    /**************************************************************************/
    /*************************MOE: up proj gmm ********************************/
    /**************************************************************************/
    opName = "groupMatmulOp1";
    OpsInputAddr InputGroupMatmul1{initRoutingOp->GetOutput()[0], computeTokensOp->GetOutput()[0]};
    weightName = weightHead + "mlp.experts.w13_weight";
    GroupedMatmulArgs groupMatmulArgs1(int(OpArgs.batch_size * OpArgs.seq_len * OpArgs.topk),
                                       OpArgs.expert_weight_dim * 2 / OpArgs.ranks, OpArgs.hidden_size,
                                       (OpArgs.expert_weight_dim * 2 / OpArgs.ranks));
    auto groupMatmulOp1 = std::make_shared<OpRunnerGroupMatmul<DataType>>(
        opName, InputGroupMatmul1, weight_[weightName], groupMatmulArgs1, OpArgs.num_expert,
        OpArgs.OpPath["group_matmul"], "tiled_grouped_matmul_up_gate", workSpace_, OpArgs);
    groupMatmulOp1->Build(Converter, layerId);
    OpRunners_.emplace(opName, groupMatmulOp1);

    /**************************************************************************/
    /****************************MOE: swigluOp ********************************/
    /**************************************************************************/
    opName = "swigluOp";
    OpsInputAddr InputSwiglu{groupMatmulOp1->GetOutput()[0], computeTokensOp->GetOutput()[0]};
    auto swigluOp = std::make_shared<OpRunnerSwiglu<DataType>>(opName, InputSwiglu, workSpace_, OpArgs);
    swigluOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, swigluOp);

    /**************************************************************************/
    /****************************MOE: down proj gmm ***************************/
    /**************************************************************************/
    opName = "groupMatmulOp2";
    OpsInputAddr InputGroupMatmul2{swigluOp->GetOutput()[0], computeTokensOp->GetOutput()[0]};
    weightName = weightHead + "mlp.experts.w2_weight";
    GroupedMatmulArgs groupMatmulArgs2(int(OpArgs.batch_size * OpArgs.seq_len * OpArgs.topk), OpArgs.hidden_size,
                                       OpArgs.expert_weight_dim / OpArgs.ranks, OpArgs.hidden_size);
    auto groupMatmulOp2 = std::make_shared<OpRunnerGroupMatmul<DataType>>(
        opName, InputGroupMatmul2, weight_[weightName], groupMatmulArgs2, OpArgs.num_expert,
        OpArgs.OpPath["group_matmul"], "tiled_grouped_matmul_down", workSpace_, OpArgs, false);
    groupMatmulOp2->Build(Converter, layerId);
    OpRunners_.emplace(opName, groupMatmulOp2);

    /**************************************************************************/
    /*******************************MOE: Finalize *****************************/
    /**************************************************************************/
    opName = "finalizeOp";
    OpsInputAddr InputFinalize{groupMatmulOp2->GetOutput()[0], topkOp->GetOutput()[0], initRoutingOp->GetOutput()[1],
                               topkOp->GetOutput()[1]};
    auto finalizeOp = std::make_shared<OpRunnerFinalizeRouting<DataType>>(opName, InputFinalize, workSpace_, OpArgs,
                                                                          OpArgs.ranks > 1);
    finalizeOp->Build(Converter, layerId);
    OpRunners_.emplace(opName, finalizeOp);

    /**************************************************************************/
    /*******************************MOE: AllReduce  *************************/
    /**************************************************************************/
    auto layerOutput = finalizeOp->GetOutput();
    if (OpArgs.ranks > 1) {
        opName = "moeAllReduceOp";
        auto moeAllReduceOp = std::make_shared<OpAllReduce<DataType>>(
            opName, (DataType*)finalizeOp->GetOutput()[0], OpArgs.batch_size * OpArgs.seq_len * OpArgs.hidden_size,
            workSpace_, OpArgs);
        moeAllReduceOp->Build(Converter, layerId);
        OpRunners_.emplace(opName, moeAllReduceOp);
        layerOutput = moeAllReduceOp->GetOutput();
    }

    OpOutput_ = layerOutput;
    OpOutput_.push_back(addRmsNormPrepareMLPOp->GetOutput()[1]);
    OpOutput_.push_back(aux_hidden_states);
    return MEGA_OK;
}
template <typename DataType>
Result Qwen3Layer<DataType>::GenerateOutput()
{
    return 0;
}

template <typename DataType>
Result Qwen3Layer<DataType>::Check()
{
    for (auto iter = OpRunners_.begin(); iter != OpRunners_.end(); iter++) {
        if (iter->second->Check()) {
            std::cout << iter->second->GetName() << " dump failed!!" << std::endl;
        } else {
            std::cout << iter->second->GetName() << " dump successful!!" << std::endl;
        }
    }
    return 0;
}
template class Qwen3Layer<bfloat16>;  // 实例化整个类
}  // namespace Mega

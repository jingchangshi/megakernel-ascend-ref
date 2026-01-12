/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.Date: 2025-12-22 15:42:10
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.LastEditTime: 2025-12-22 16:07:22
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.FilePath: \megakernel\examples\qwen3-30B\graph\qwen3_30b.cpp
 */
//
// Created by x00464572 on 2025/11/6.
//
#include "qwen3_30b.h"
#include <memory>
#include "op_allgather.h"
#include "op_reshape_cache.h"
namespace Mega {
template <typename DataType>
Result Qwen3_30B<DataType>::Build(OpGraphTileConverter& Converter, uint32_t layerId)
{
    // embedding -- start
    int64_t* inputIds = InputIds_;
    DataType* vocab_weight = (DataType*)weight_["model.embed_tokens.weight"];
    auto inputTokensNode =
        std::make_shared<InputNode>(inputIds, std::vector<int>{int(OpArgs.num_token), int(OpArgs.seq_len)});
    auto inputEmbWeightNode =
        std::make_shared<InputNode>(vocab_weight, std::vector<int>{int(OpArgs.vocab_size), int(OpArgs.hidden_size)});
    Converter.addInputNode(inputEmbWeightNode);
    Converter.addInputNode(inputTokensNode);
    std::string opName = "OpRunnerGatherV2Op";
    // 这里不用workspace
    auto embeddingOp = std::make_shared<OpRunnerGatherV2<DataType>>(opName, vocab_weight, inputIds, OpArgs);
    embeddingOp->Build(Converter, 0);
    OpRunners_.emplace(opName, embeddingOp);
    DataType* hiddenState = (DataType*)(embeddingOp->GetOutput()[0]);
    // embedding -- end
    GenerateOutput();
    DataType* residual = (DataType*)Residual_;
    auto inputResidualNode =
        std::make_shared<InputNode>(0, residual, std::vector<int>{int(OpArgs.num_token), int(OpArgs.hidden_size)});
    workSpace_[0] = {};
    for (uint32_t i = 0; i < OpArgs.layerCount; i++) {
        // 组建tileGraph
        auto inputPositionIdNode = std::make_shared<InputNode>(i, positionId_, std::vector<int>{int(OpArgs.num_token)});

        auto inputCosSinCacheNode = std::make_shared<InputNode>(
            i, cosSinCache_, std::vector<int>{int(OpArgs.num_token), int(OpArgs.rotaryDim)});

        Converter.addInputNode(inputPositionIdNode);
        Converter.addInputNode(inputCosSinCacheNode);
        auto layer = std::make_shared<Qwen3Layer<DataType>>(
            hiddenState, residual, positionId_, cosSinCache_, (void*)((*KCache_)[i]), (void*)((*VCache_)[i]),
            KVSlotMapping_, FAMask_, KVBlockTable_, KVSeqsLens_, max_seq_len_, i, weight_, OpArgs, &(workSpace_[0]));
        layersPtr_.push_back(layer);
        layer->Build(Converter, i);
        // vnode
        hiddenState = (DataType*)(layer->GetOutput()[0]);
        residual = (DataType*)(layer->GetOutput()[1]);
        auto fakeNode = std::make_shared<OpNode>(i, i + 1, std::vector<void*>{hiddenState, residual});
        Converter.addOp(fakeNode);
    }
    opName = "lmHeadMatmulOp";
    MatmulArgs lmHeadMatmulArgs(OpArgs.num_token, OpArgs.vocab_size / OpArgs.ranks, OpArgs.hidden_size,
                                OpArgs.num_token, 3200);
    DataType* lmhead_weight = (DataType*)weight_["lm_head.weight"];
    auto lmHeadMatmulOp = std::make_shared<OpRunnerMatmul<DataType>>(
        opName, (DataType*)hiddenState, lmhead_weight, &workSpace_[0], lmHeadMatmulArgs, OpArgs.OpPath["matmul"],
        "tiled_matmul_lm", OpArgs,OpArgs.ranks > 1, false);
    lmHeadMatmulOp->Build(Converter, OpArgs.layerCount);
    OpRunners_.emplace(opName, lmHeadMatmulOp);
    OpOutput_.push_back(lmHeadMatmulOp->GetOutput()[0]);
    if (OpArgs.ranks > 1) {
        opName = "allGatherOp";
        auto allGatherOp = std::make_shared<OpAllGather<DataType>>(
            opName, (DataType*)lmHeadMatmulOp->GetOutput()[0], OpArgs.num_token * OpArgs.vocab_size / OpArgs.ranks, &workSpace_[0], OpArgs);
        allGatherOp->Build(Converter, OpArgs.layerCount);
        OpRunners_.emplace(opName, allGatherOp);
        OpOutput_=allGatherOp->GetOutput();
    }
    //    OpOutput_.push_back(residual);
    return 0;
}

template <typename DataType>
Result Qwen3_30B<DataType>::GenerateOutput()
{
    DataType* residual = nullptr;
    size_t ResidualSize = OpArgs.num_token * OpArgs.hidden_size * sizeof(DataType);
    aclrtMalloc((void**)&(residual), ResidualSize, ACL_MEM_MALLOC_HUGE_FIRST);
    Residual_ = residual;
    return 0;
}

template <typename DataType>
Result Qwen3_30B<DataType>::Check()
{
    std::shared_ptr<OpRunnerGatherV2<DataType>> embeddingOp =
        std::static_pointer_cast<OpRunnerGatherV2<DataType>>(OpRunners_["OpRunnerGatherV2Op"]);
    if (embeddingOp->Check()) {
        std::cout << "gather dump failed!!" << std::endl;
    } else {
        std::cout << "gather dump successful!" << std::endl;
    }

    std::shared_ptr<OpRunnerSplitRmsNorm<DataType>> addRmsNormPrepareATTNOp =
        std::static_pointer_cast<OpRunnerSplitRmsNorm<DataType>>(
            GetLayers(0)->GetOpOutputs()["addRmsNormPrepareATTNOp"]);
    if (addRmsNormPrepareATTNOp->Check()) {
        std::cout << "rms_norm Attn dump failed!!" << std::endl;
    } else {
        std::cout << "rms_norm Attn dump successful!" << std::endl;
    }

    std::shared_ptr<OpRunnerMatmul<DataType>> qkvProjMatmulOp =
        std::static_pointer_cast<OpRunnerMatmul<DataType>>(GetLayers(0)->GetOpOutputs()["qkvProjMatmulOp"]);
    if (qkvProjMatmulOp->Check()) {
        std::cout << "qkvProj Matmul dump failed!!" << std::endl;
    } else {
        std::cout << "qkvProj Matmul dump successful!" << std::endl;
    }

    std::shared_ptr<OpRunnerSplitRmsNorm<DataType>> splitRmsNormQOp =
        std::static_pointer_cast<OpRunnerSplitRmsNorm<DataType>>(GetLayers(0)->GetOpOutputs()["splitRmsNormQOp"]);
    if (splitRmsNormQOp->Check()) {
        std::cout << "split rms norm Q dump failed!" << std::endl;
    } else {
        std::cout << "split rms norm Q dump successful!" << std::endl;
    }

    std::shared_ptr<OpRunnerSplitRmsNorm<DataType>> splitRmsNormKOp =
        std::static_pointer_cast<OpRunnerSplitRmsNorm<DataType>>(GetLayers(0)->GetOpOutputs()["splitRmsNormKOp"]);
    if (splitRmsNormKOp->Check()) {
        std::cout << "split rms norm K dump failed!" << std::endl;
    } else {
        std::cout << "split rms norm K dump successful!" << std::endl;
    }

    std::shared_ptr<OpRunnerRope<DataType>> ropeOp =
        std::static_pointer_cast<OpRunnerRope<DataType>>(GetLayers(0)->GetOpOutputs()["ropeOp"]);
    if (ropeOp->Check()) {
        std::cout << "rope dump failed!" << std::endl;
    } else {
        std::cout << "rope dump successful!" << std::endl;
    }

    std::shared_ptr<OpRunnerReshapeCache<DataType>> reshapeOp =
        std::static_pointer_cast<OpRunnerReshapeCache<DataType>>(GetLayers(0)->GetOpOutputs()["reshapeOp"]);
    if (reshapeOp->Check()) {
        std::cout << "reshape dump failed!" << std::endl;
    } else {
        std::cout << "reshape dump successful!" << std::endl;
    }

    std::shared_ptr<OpRunnerFAI<DataType>> faiOp =
        std::static_pointer_cast<OpRunnerFAI<DataType>>(GetLayers(0)->GetOpOutputs()["faiOp"]);
    if (faiOp->Check()) {
        std::cout << "fai dump failed!" << std::endl;
    } else {
        std::cout << "fai dump successful!" << std::endl;
    }

    std::shared_ptr<OpRunnerMatmul<DataType>> oProjMatmulOp =
        std::static_pointer_cast<OpRunnerMatmul<DataType>>(GetLayers(0)->GetOpOutputs()["oProjMatmulOp"]);
    if (oProjMatmulOp->Check()) {
        std::cout << "oProj Matmul dump failed!!" << std::endl;
    } else {
        std::cout << "oProj Matmul dump successful!" << std::endl;
    }

    if(OpArgs.ranks > 1){
        std::shared_ptr<OpAllReduce<DataType>> allReduceOp =
        std::static_pointer_cast<OpAllReduce<DataType>>(
            GetLayers(0)->GetOpOutputs()["allReduceOp"]);
        if (allReduceOp->Check()) {
            std::cout << "all reduce dump failed!!" << std::endl;
        } else {
            std::cout << "all reduce dump successful!" << std::endl;
        }
    }

    std::shared_ptr<OpRunnerSplitRmsNorm<DataType>> addRmsNormPrepareMLPOp =
        std::static_pointer_cast<OpRunnerSplitRmsNorm<DataType>>(
            GetLayers(0)->GetOpOutputs()["addRmsNormPrepareMLPOp"]);
    if (addRmsNormPrepareMLPOp->Check()) {
        std::cout << "rms_norm MLP dump failed!!" << std::endl;
    } else {
        std::cout << "rms_norm MLP dump successful!" << std::endl;
    }

    return 0;
}

template class Qwen3_30B<bfloat16>;  // 实例化整个类
}  // namespace Mega
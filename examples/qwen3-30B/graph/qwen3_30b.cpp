//
// Created by x00464572 on 2025/11/6.
//
#include "qwen3_30b.h"
#include <memory>
namespace Mega {
template <typename DataType>
Result Qwen3_30B<DataType>::Build(OpGraphTileConverter &Converter, uint32_t layerId)
{
    bfloat16 *hiddenState = (bfloat16 *)HiddenState_;
    bfloat16 *residual = (bfloat16 *)Residual_;
    // prepare_attn
    auto inputHiddenStateNode =
        std::make_shared<InputNode>(0, hiddenState, std::vector<int>{int(OpArgs.num_token), int(OpArgs.hidden_size)});

    auto inputResidualNode =
        std::make_shared<InputNode>(0, residual, std::vector<int>{int(OpArgs.num_token), int(OpArgs.hidden_size)});

    Converter.addInputNode(inputHiddenStateNode);
    Converter.addInputNode(inputResidualNode);

    for (uint32_t i = 0; i < OpArgs.layerCount; i++) {
        // 组建tileGraph
        auto inputPositionIdNode = std::make_shared<InputNode>(i, positionId_, std::vector<int>{int(OpArgs.num_token)});

        auto inputCosSinCacheNode =
            std::make_shared<InputNode>(i, cosSinCache_, std::vector<int>{int(OpArgs.num_token), int(OpArgs.rotaryDim)});

        Converter.addInputNode(inputPositionIdNode);
        Converter.addInputNode(inputCosSinCacheNode);

        workSpace_[i] = {};
        auto layer = std::make_shared<Qwen3Layer<bfloat16>>(hiddenState, residual, positionId_, cosSinCache_,
                                                            (*KCache_)[i], (*VCache_)[i], KVSlotMapping_, FAMask_,
                                                            KVBlockTable_, KVSeqsLens_, max_seq_len_, i, weight_, OpArgs, &(workSpace_[0]));
        layersPtr_.push_back(layer);
        layer->Build(Converter, i);
        // vnode
        hiddenState = (bfloat16 *)(layer->GetOutput()[0]);
        residual = (bfloat16 *)(layer->GetOutput()[1]);
        auto fakeNode = std::make_shared<OpNode>(i, i + 1, std::vector<void*>{hiddenState, residual});
        Converter.addOp(fakeNode);
    }
    OpOutput_.push_back(hiddenState);
    OpOutput_.push_back(residual);
    return 0;
}

template <typename DataType>
Result Qwen3_30B<DataType>::GenerateOutput()
{
    return 0;
}

template<typename DataType>
Result Qwen3_30B<DataType>::Check()
{
    std::shared_ptr<OpRunnerSplitRmsNorm<bfloat16>> addRmsNormPrepareATTNOp = std::static_pointer_cast<OpRunnerSplitRmsNorm<bfloat16>>(
            GetLayers(0)->GetOpOutputs()["addRmsNormPrepareATTNOp"]);
    if (addRmsNormPrepareATTNOp->Check()) {
        puts("rms_norm Attn check failed!!");
    } else {
        puts("Prepare Attn check successful!");
    }

    std::shared_ptr<OpRunnerMatmul<bfloat16>> matmul0_OP = std::static_pointer_cast<OpRunnerMatmul<bfloat16>>(
            GetLayers(0)->GetOpOutputs()["qkvProjMatmulOp"]);
    if (matmul0_OP->Check()) {
        puts("matmul0 check failed!!");
    } else {
        puts("matmul0 check successful!");
    }

    std::shared_ptr<OpRunnerSplitRmsNorm<bfloat16>> splitRmsNormQOp = std::static_pointer_cast<OpRunnerSplitRmsNorm<bfloat16>>(GetLayers(0)->GetOpOutputs()["splitRmsNormQOp"]);
    if (splitRmsNormQOp->Check()) {
        puts("split rms norm Q check failed!");
    } else {
        puts("split rms norm Q check successful!");
    }

    std::shared_ptr<OpRunnerSplitRmsNorm<bfloat16>> splitRmsNormKOp = std::static_pointer_cast<OpRunnerSplitRmsNorm<bfloat16>>(GetLayers(0)->GetOpOutputs()["splitRmsNormKOp"]);
    if (splitRmsNormKOp->Check()) {
        puts("split rms norm K check failed!");
    } else {
        puts("split rms norm K check successful!");
    }
    
    std::shared_ptr<OpRunnerRope<bfloat16>> ropeOp = std::static_pointer_cast<OpRunnerRope<bfloat16>>(GetLayers(0)->GetOpOutputs()["ropeOp"]);
    if (ropeOp->Check()) {
        puts("rope check failed!");
    } else {
        puts("rope check successful!");
    }

    return 0;
}

template class Qwen3_30B<bfloat16>;  // 实例化整个类
}
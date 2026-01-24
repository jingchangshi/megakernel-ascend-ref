/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.Date: 2025-12-22 15:42:10
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.LastEditTime: 2025-12-22 16:12:24
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.FilePath: \megakernel\examples\qwen3-30B\graph\qwen3_30b.h
 */
//
// Created by x00464572 on 2025/11/6.
//

#ifndef MEGAKERNEL_QWEN3_30B_H
#define MEGAKERNEL_QWEN3_30B_H
#include <map>
#include "qwen3_layer.h"
#include "op_gather_v2.h"
#include "op_runner.h"
namespace Mega {
template <typename DataType>
class Qwen3_30B : public OpRunner {
public:
    Qwen3_30B() = default;
    Qwen3_30B(int64_t *InputIds, void *positionId, std::vector<uint64_t> layers_to_capture, void *cosSinCache,
              std::vector<uint64_t> *KCache, std::vector<uint64_t> *VCache, void *KVSlotMapping, void *FAMask,
              void *KVBlockTable, void *KVSeqsLens, std::map<std::string, DataType *> &weight, ModelArgs &opArgs)
        : InputIds_(InputIds),
          positionId_(positionId),
          layersToCapture_(layers_to_capture),
          cosSinCache_(cosSinCache),
          KCache_(KCache),
          VCache_(VCache),
          KVSlotMapping_(KVSlotMapping),
          FAMask_(FAMask),
          KVBlockTable_(KVBlockTable),
          KVSeqsLens_(KVSeqsLens),
          weight_(weight),
          OpArgs(opArgs)
    {
        OpInput_.push_back(reinterpret_cast<void*>(InputIds));
        OpInput_.push_back(positionId);
        OpInput_.push_back(cosSinCache);
        OpInput_.push_back(KCache);
        OpInput_.push_back(VCache);
        OpInput_.push_back(KVSlotMapping);
        OpInput_.push_back(FAMask);
        OpInput_.push_back(KVBlockTable);
    }

    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    std::map<std::string, std::shared_ptr<OpRunner>> &GetOpOutputs()
    {
        return OpRunners_;
    }

    std::shared_ptr<OpRunnerGatherV2<DataType>> GetEmbeding()
    {
        return embeddingPtr_;
    }

    std::shared_ptr<Qwen3Layer<DataType>> GetLayers(uint32_t id)
    {
        return layersPtr_[id];
    }

    Result GenerateOutput() override;

    Result Check() override;

    OpsOutputAddr &GetAuxHiddenStates()
    {
        return auxHiddenStates_;
    }

    OpsOutputAddr &GetAuxResiduals()
    {
        return auxResiduals_;
    }

private:
    ModelArgs OpArgs;
    std::map<std::string, DataType *> weight_;
    std::map<std::string, std::shared_ptr<OpRunner>> OpRunners_;
    int64_t *InputIds_;
    DataType *Residual_;
    void *positionId_;
    void *cosSinCache_;
    std::vector<uint64_t> *KCache_;
    std::vector<uint64_t> *VCache_;
    void *KVSlotMapping_;
    void *FAMask_;
    void *KVBlockTable_;
    void *KVSeqsLens_;
    std::vector<std::shared_ptr<Qwen3Layer<bfloat16>>> layersPtr_;
    std::shared_ptr<OpRunnerGatherV2<bfloat16>> embeddingPtr_;
    GroupWorkSpace workSpace_;
    std::vector<uint64_t> layersToCapture_;
    OpsOutputAddr auxHiddenStates_;
    OpsOutputAddr auxResiduals_;
};
}
#endif  //MEGAKERNEL_QWEN3_30B_H

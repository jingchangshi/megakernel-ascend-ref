//
// Created by x00464572 on 2025/11/6.
//

#ifndef MEGAKERNEL_QWEN3_30B_H
#define MEGAKERNEL_QWEN3_30B_H
#include <map>
#include "qwen3_layer.h"
#include "op_runner.h"
namespace Mega {
template <typename DataType>
class Qwen3_30B : public OpRunner {
public:
    Qwen3_30B(DataType *HiddenState, DataType *Residual, void *positionId, void *cosSinCache,
              std::vector<void *> *KCache, std::vector<void *> *VCache, void *KVSlotMapping, void *FAMask,
              void *KVBlockTable, void *KVSeqsLens, uint64_t max_seq_len, std::map<std::string, DataType *> &weight, ModelArgs &opArgs)
        : HiddenState_(HiddenState),
          Residual_(Residual),
          positionId_(positionId),
          cosSinCache_(cosSinCache),
          KCache_(KCache),
          VCache_(VCache),
          KVSlotMapping_(KVSlotMapping),
          FAMask_(FAMask),
          KVBlockTable_(KVBlockTable),
          KVSeqsLens_(KVSeqsLens),
          max_seq_len_(max_seq_len),
          weight_(weight),
          OpArgs(opArgs)
    {
        OpInput_.push_back(HiddenState);
        OpInput_.push_back(Residual);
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

    std::shared_ptr<Qwen3Layer<DataType>> GetLayers(uint32_t id)
    {
        return layersPtr_[id];
    }

    Result GenerateOutput() override;

    Result Check() override;

private:
    ModelArgs OpArgs;
    std::map<std::string, DataType *> weight_;
    std::map<std::string, std::shared_ptr<OpRunner>> OpRunners_;
    DataType *HiddenState_;
    DataType *Residual_;
    void *positionId_;
    void *cosSinCache_;
    std::vector<void *> *KCache_;
    std::vector<void *> *VCache_;
    void *KVSlotMapping_;
    void *FAMask_;
    void *KVBlockTable_;
    void *KVSeqsLens_;
    uint64_t max_seq_len_;
    std::vector<std::shared_ptr<Qwen3Layer<bfloat16>>> layersPtr_;
    GroupWorkSpace workSpace_;
};

    template<typename DataType>
    Result Qwen3_30B<DataType>::Check()
    {
        return 0;
    }
}
#endif  //MEGAKERNEL_QWEN3_30B_H

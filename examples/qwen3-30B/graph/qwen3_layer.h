//
// Created by x00464572 on 2025/11/3.
//

#ifndef MEGAKERNEL_QWEN3_LAYER_H
#define MEGAKERNEL_QWEN3_LAYER_H

#include <map>
#include "op_runner.h"
#include "data_type.h"
#include "op_add_rms_norm.h"
#include "op_matmul.h"
#include "op_split_rms_norm.h"
#include "op_rope.h"
#include "op_reshape_cache.h"
#include "op_fai.h"
#include "op_topk_softmax.h"
#include "op_compute_expert_tokens.h"
#include "op_group_matmul.h"
#include "op_swiglu.h"
#include "op_finalize_routing.h"
#include "op_init_routing.h"
#include "op_allreduce.h"

namespace Mega {
template <typename DataType>
class Qwen3Layer : public OpRunner {
public:
    Qwen3Layer(DataType *HiddenState, DataType *Residual, void *positionId, void *cosSinCache, void *KCache, void *VCache,
               void *KVSlotMapping, void *FAMask, void *KVBlockTable, void *KVSeqsLens, uint64_t max_seq_len, uint32_t layerId,
               std::map<std::string, bfloat16 *> &weight, ModelArgs &opArgs, LayerWorkSpace *workSpace)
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
          layerId_(layerId),
          weight_(weight),
          OpArgs(opArgs),
          workSpace_(workSpace)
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

    Result GenerateOutput() override;

    Result Check() override;

private:
    ModelArgs OpArgs;
    uint32_t layerId_;
    std::map<std::string, DataType *> weight_;
    std::map<std::string, std::shared_ptr<OpRunner>> OpRunners_;
    DataType *HiddenState_;
    DataType *Residual_;
    void *positionId_;
    void *cosSinCache_;
    void *KCache_;
    void *VCache_;
    void *KVSlotMapping_;
    void *FAMask_;
    void *KVBlockTable_;
    void *KVSeqsLens_;
    uint64_t max_seq_len_;
    LayerWorkSpace *workSpace_;
};

    template<typename DataType>
    Result Qwen3Layer<DataType>::Check()
    {
        return 0;
    }
}
#endif  //MEGAKERNEL_QWEN3_LAYER_H

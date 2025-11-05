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
namespace Mega {
template <typename DataType>
class Qwen3Layer : public OpRunner {
public:
    Qwen3Layer(void *HiddenState, void *Residual, void *positionId, void *cosSinCache, void *KCache, void *VCache,  void *KVSlotMapping,
               uint32_t layerId, std::map<std::string, bfloat16 *> &weight, ModelArgs &opArgs)
               : HiddenState_(HiddenState),
                 Residual_(Residual),
                 positionId_(positionId),
                 cosSinCache_(cosSinCache),
                 KCache_(KCache),
                 VCache_(VCache),
                 KVSlotMapping_(KVSlotMapping),
        layerId_(layerId),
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
    }

    Result Build(OpGraphTileConverter &Converter) override;
    std::map<std::string, std::shared_ptr<OpRunner>> &GetOpOutputs()
    {
        return OpRunners_;
    }

    Result GenerateOutput() override;

private:
    ModelArgs OpArgs;
    uint32_t layerId_;
    std::map<std::string, DataType *> weight_;
    std::map<std::string, std::shared_ptr<OpRunner>> OpRunners_;
    void *HiddenState_;
    void *Residual_;
    void *positionId_;
    void *cosSinCache_;
    void *KCache_;
    void *VCache_;
    void *KVSlotMapping_;
};
}
#endif  //MEGAKERNEL_QWEN3_LAYER_H

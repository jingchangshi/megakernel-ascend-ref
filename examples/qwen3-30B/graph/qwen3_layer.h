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
    Qwen3Layer(OpsInputAddr &OpInput_, uint32_t layerId, std::map<std::string, bfloat16 *> &weight, ModelArgs &opArgs)
        : OpRunner(OpInput_),
          layerId_(layerId),
          weight_(weight),
          OpArgs(opArgs)
    {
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
};
}
#endif  //MEGAKERNEL_QWEN3_LAYER_H

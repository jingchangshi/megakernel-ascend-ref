//
// Created by j50054405 on 2025/10/29.
//

#ifndef MEGAKERNEL_OP_COMPUTE_EXPERT_TOKENS_H
#define MEGAKERNEL_OP_COMPUTE_EXPERT_TOKENS_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
class OpRunnerComputeExpertTokens : public OpRunner {
public:
    OpRunnerComputeExpertTokens(std::string &name, OpsInputAddr& OpInput, LayerWorkSpace *workSpace, ModelArgs& opArgs) :
    OpRunner(name), OpArgs(opArgs) {
        OpInput_ = OpInput;
        LayerWorkSpace_ = workSpace;
        tilingData_ = nullptr;
    }

    Result Build(OpGraphTileConverter& Converter, uint32_t layerId) override;

    Result GenerateOutput() override;

    Result Check() override;

private:
    ModelArgs OpArgs;
    int32_t inputExpertNum_;
    int64_t userWorkspaceSize_;
    void *tilingData_;
};
}
#endif  //MEGAKERNEL_OP_COMPUTE_EXPERT_TOKENS_H

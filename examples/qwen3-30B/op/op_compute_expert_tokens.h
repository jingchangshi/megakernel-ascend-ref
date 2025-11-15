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
    OpRunnerComputeExpertTokens(OpsInputAddr &OpInput_, ModelArgs &opArgs) : OpRunner(OpInput_), OpArgs(opArgs) {}

    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    Result GenerateOutput() override;

    Result Check();

private:
    ModelArgs OpArgs;
};
}
#endif  //MEGAKERNEL_OP_COMPUTE_EXPERT_TOKENS_H

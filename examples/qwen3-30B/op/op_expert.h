//
// Created by x00464572 on 2025/10/27.
//

#ifndef MEGAKERNEL_OP_EXPERT_H
#define MEGAKERNEL_OP_EXPERT_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
class OpRunnerExpert : public OpRunner {
public:
    OpRunnerExpert(std::string &name, OpsInputAddr &OpInput, ModelArgs &opArgs) : OpRunner(name), OpArgs(opArgs) {
        OpInput_ = OpInput;
    }

    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    Result GenerateOutput() override;

    Result Check() override;

private:
    ModelArgs OpArgs;
};
}
#endif  //MEGAKERNEL_OP_EXPERT_H

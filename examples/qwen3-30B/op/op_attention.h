//
// Created by x00464572 on 2025/10/23.
//

#ifndef MEGAKERNEL_OP_ATTENTION_H
#define MEGAKERNEL_OP_ATTENTION_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
class OpRunnerAttention : public OpRunner {
public:
    OpRunnerAttention(OpsInputAddr &OpInput_, ModelArgs &opArgs) : OpRunner(OpInput_), OpArgs(opArgs) {}

    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    Result GenerateOutput() override;

private:
    ModelArgs OpArgs;
};
}

#endif  //MEGAKERNEL_OP_ATTENTION_H

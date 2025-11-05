//
// Created by x00464572 on 2025/10/27.
//

#ifndef MEGAKERNEL_OP_ADD_RMS_NORM_H
#define MEGAKERNEL_OP_ADD_RMS_NORM_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
template <typename DataType>
class OpRunnerAddRmsNorm : public OpRunner {
public:
    OpRunnerAddRmsNorm(OpsInputAddr &OpInput, DataType *weight, ModelArgs &opArgs)
        : OpRunner(OpInput),
          weight_(weight),
          OpArgs(opArgs)
    {
        OpInput_.push_back(weight);
    }

    Result Build(OpGraphTileConverter &Converter) override;

    Result GenerateOutput() override;
    Result Check();

private:
    ModelArgs OpArgs;
    DataType *weight_;

    uint64_t InputXSize_;
    uint64_t InputGammaSize_;
    uint64_t RstdSize_;
};
}
#endif  //MEGAKERNEL_OP_ADD_RMS_NORM_H

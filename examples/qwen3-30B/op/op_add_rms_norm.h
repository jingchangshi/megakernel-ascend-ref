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
    OpRunnerAddRmsNorm(DataType *hiddenState, DataType *residual, DataType *weight, ModelArgs &opArgs)
        : hiddenState_(hiddenState),
          residual_(residual),
          weight_(weight),
          OpArgs(opArgs)
    {
        OpInput_.push_back((void *)hiddenState);
        OpInput_.push_back((void *)residual);
        OpInput_.push_back(weight);
    }

    Result Build(OpGraphTileConverter &Converter) override;

    Result GenerateOutput() override;

    Result Check();

private:
    ModelArgs OpArgs;
    DataType *hiddenState_;
    DataType *residual_;
    DataType *weight_;

    uint64_t InputXSize_;
    uint64_t InputGammaSize_;
    uint64_t RstdSize_;
};
}
#endif  //MEGAKERNEL_OP_ADD_RMS_NORM_H

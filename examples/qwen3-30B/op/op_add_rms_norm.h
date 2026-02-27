//
// Created by x00464572 on 2025/10/27.
//

#ifndef MEGAKERNEL_OP_ADD_RMS_NORM_H
#define MEGAKERNEL_OP_ADD_RMS_NORM_H
#include <map>
#include "common.h"
#include "op_runner.h"
namespace Mega {
template <typename DataType>
class OpRunnerAddRmsNorm : public OpRunner {
public:
    OpRunnerAddRmsNorm(std::string &name, DataType *hiddenState, DataType *residual, DataType *weight,
                       LayerWorkSpace *workSpace, ModelArgs &opArgs, bool isTile = true)
        : OpRunner(name, opArgs),
          hiddenState_(hiddenState),
          residual_(residual),
          weight_(weight),
          isTile_(isTile)
    {
        OpInput_.push_back((void *)hiddenState);
        OpInput_.push_back((void *)residual);
        OpInput_.push_back(weight);
        LayerWorkSpace_ = workSpace;
    }

    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    Result GenerateOutput() override;

    Result Check() override;

private:
    DataType *hiddenState_;
    DataType *residual_;
    DataType *weight_;

    uint64_t InputXSize_;
    uint64_t InputGammaSize_;
    uint64_t RstdSize_;
    bool isTile_;

};
}
#endif  //MEGAKERNEL_OP_ADD_RMS_NORM_H

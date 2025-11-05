//
// Created by x00464572 on 2025/10/27.
//

#ifndef MEGAKERNEL_OP_SPLIT_RMS_NORM_H
#define MEGAKERNEL_OP_SPLIT_RMS_NORM_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
template <typename DataType>
class OpRunnerSplitRmsNorm : public OpRunner {
public:
    OpRunnerSplitRmsNorm(OpsInputAddr &OpInput, DataType *weight, ModelArgs &opArgs, uint32_t OffsetIn,
                         uint32_t strideQKVIn, uint32_t strideIn)
        : OpRunner(OpInput),
          weight_(weight),
          OpArgs(opArgs),
          Offset(OffsetIn),
          strideQKV(strideQKVIn),
          stride_(strideIn)
    {
        OpInput_.push_back(weight);
    }

    Result Build(OpGraphTileConverter &Converter) override;

    Result GenerateOutput() override;

    Result Check();

private:
    ModelArgs OpArgs;
    DataType *weight_;
    uint32_t Offset;
    uint32_t strideQKV;
    uint32_t stride_;
    uint64_t InputYSize_;
    uint64_t RstdSize_;
};
}
#endif  //MEGAKERNEL_OP_SPLIT_RMS_NORM_H

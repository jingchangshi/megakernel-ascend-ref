//
// Created by x00464572 on 2025/10/27.
//

#ifndef MEGAKERNEL_OP_SPLIT_RMS_NORM_H
#define MEGAKERNEL_OP_SPLIT_RMS_NORM_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
class OpRunnerSplitRmsNorm : public OpRunner {
public:
    OpRunnerSplitRmsNorm(OpsInputAddr &OpInput_, ModelArgs &opArgs, uint32_t OffsetIn, uint32_t strideQKVIn,
                         uint32_t strideIn)
        : OpRunner(OpInput_),
          OpArgs(opArgs),
          Offset(OffsetIn),
          strideQKV(strideQKVIn),
          stride_(strideIn)
    {
    }

    Result Build(OpGraphTileConverter &Converter) override;

    Result GenerateOutput() override;

private:
    ModelArgs OpArgs;
    uint32_t Offset;
    uint32_t strideQKV;
    uint32_t stride_;
};
}
#endif  //MEGAKERNEL_OP_SPLIT_RMS_NORM_H

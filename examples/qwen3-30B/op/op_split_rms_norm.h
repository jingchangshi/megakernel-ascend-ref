//
// Created by x00464572 on 2025/10/27.
//

#ifndef MEGAKERNEL_OP_SPLIT_RMS_NORM_H
#define MEGAKERNEL_OP_SPLIT_RMS_NORM_H
#include <map>
#include "common.h"
#include "op_runner.h"
namespace Mega {
template <typename DataType>
class OpRunnerSplitRmsNorm : public OpRunner {
public:
    OpRunnerSplitRmsNorm(std::string &name, DataType *input, DataType *weight, LayerWorkSpace *workSpace,
                         ModelArgs &opArgs, uint32_t OffsetIn,
                         uint32_t strideQKVIn, uint32_t strideSplit, uint32_t strideIn, uint32_t tileSize, bool isTile = true)
        : OpRunner(name, opArgs),
          weight_(weight),
          Offset(OffsetIn),
          strideQKV(strideQKVIn),
          strideSplit(strideSplit),
          stride_(strideIn),
          tileSize_(tileSize),
          isTile_(isTile)
    {
        OpInput_.push_back(input);
        OpInput_.push_back(weight);
        LayerWorkSpace_ = workSpace;
    }

    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    Result GenerateOutput() override;

    Result Check() override;

private:
    DataType *weight_;
    uint32_t Offset;
    uint32_t strideQKV;
    uint32_t strideSplit;
    uint32_t stride_;
    uint64_t InputYSize_;
    uint64_t RstdSize_;
    uint32_t tileSize_;
    bool isTile_;
};
}
#endif  //MEGAKERNEL_OP_SPLIT_RMS_NORM_H

//
// Created by j50054405 on 2025/10/29.
//

#ifndef MEGAKERNEL_OP_ROPE_H
#define MEGAKERNEL_OP_ROPE_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
template <typename DataType>
class OpRunnerRope : public OpRunner {
public:
    OpRunnerRope(std::string &name, OpsInputAddr &OpInput, LayerWorkSpace *workSpace, ModelArgs &opArgs) : OpRunner(name, opArgs) {
        OpInput_ = OpInput;
        LayerWorkSpace_ = workSpace;
    }

    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    Result GenerateOutput() override;

    Result Check() override;

// private:
//     ModelArgs OpArgs;
};
}
#endif  //MEGAKERNEL_OP_ROPE_H

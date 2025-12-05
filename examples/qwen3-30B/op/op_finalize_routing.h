//
// Created by j50054405 on 2025/10/29.
//

#ifndef MEGAKERNEL_OP_FINALIZE_ROUTING_H
#define MEGAKERNEL_OP_FINALIZE_ROUTING_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
class OpRunnerFinalizeRouting : public OpRunner {
public:
    OpRunnerFinalizeRouting(std::string &name, OpsInputAddr &OpInput, LayerWorkSpace *workSpace, ModelArgs &opArgs, bool isShmem = false) :
    OpRunner(name), OpArgs(opArgs), allocShmem(isShmem)

    {
        OpInput_ = OpInput;
        LayerWorkSpace_ = workSpace;
    }

    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    Result GenerateOutput() override;

    Result Check() override;

private:
    ModelArgs OpArgs;
    uint64_t out_hidden_state_size_;
    int64_t workSpaceSize_;
    bool allocShmem;
};
}
#endif  //MEGAKERNEL_OP_FINALIZE_ROUTING_H

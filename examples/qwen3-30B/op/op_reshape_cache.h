//
// Created by j50054405 on 2025/10/29.
//

#ifndef MEGAKERNEL_OP_RESHAPE_CACHE_H
#define MEGAKERNEL_OP_RESHAPE_CACHE_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
class OpRunnerReshapeCache : public OpRunner {
public:
    OpRunnerReshapeCache(std::string &name, OpsInputAddr &OpInput, ModelArgs &opArgs) : OpRunner(name), OpArgs(opArgs) {
        OpInput_ = OpInput;
        tilingData_ = nullptr;
    }

    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    Result GenerateOutput() override;

    Result Check() override;

private:
    ModelArgs OpArgs;
    void *tilingData_;
};
}
#endif  //MEGAKERNEL_OP_RESHAPE_CACHE_H

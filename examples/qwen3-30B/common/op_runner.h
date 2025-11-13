//
// Created by x00464572 on 2025/10/23.
//

#ifndef MEGAKERNEL_OP_RUNNER_H
#define MEGAKERNEL_OP_RUNNER_H

#include "build_tile_graph.h"
#include "common.h"
#include "model_args.h"
namespace Mega {
class OpRunner {
public:
    OpRunner() {}
    OpRunner(OpsInputAddr &OpInput_) : OpInput_(OpInput_)
    {}
    virtual Result Build(OpGraphTileConverter &Converter, uint32_t layerId) = 0;
//    virtual Result GenerateOutput() = 0;
    inline OpsOutputAddr &GetOutput()
    {
        return OpOutput_;
    }

    virtual Result GenerateOutput() = 0;
protected:
    OpsInputAddr OpInput_;
    OpsOutputAddr OpOutput_;
};
}

#endif //MEGAKERNEL_OP_RUNNER_H

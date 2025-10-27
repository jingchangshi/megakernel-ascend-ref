//
// Created by x00464572 on 2025/10/27.
//

#ifndef MEGAKERNEL_OP_ADD_RMS_NORM_H
#define MEGAKERNEL_OP_ADD_RMS_NORM_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
    class OpRunnerAddRmsNorm : public OpRunner {
        public:
        OpRunnerAddRmsNorm(OpsInputAddr &OpInput_, ModelArgs &opArgs)
        : OpRunner(OpInput_), OpArgs(opArgs)
        {
        }

        Result Build(OpGraphTileConverter &Converter) override;

        private:
        ModelArgs OpArgs;
    };
}
#endif //MEGAKERNEL_OP_ADD_RMS_NORM_H

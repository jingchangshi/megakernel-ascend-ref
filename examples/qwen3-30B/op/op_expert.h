//
// Created by x00464572 on 2025/10/27.
//

#ifndef MEGAKERNEL_OP_EXPERT_H
#define MEGAKERNEL_OP_EXPERT_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
    class OpRunnerExpert : public OpRunner {
        public:
        OpRunnerExpert(OpsInputAddr &OpInput_, ModelArgs &opArgs)
        : OpRunner(OpInput_), OpArgs(opArgs)
        {
        }

        Result Build(OpGraphTileConverter &Converter) override;

        private:
        ModelArgs OpArgs;
    };
}
#endif //MEGAKERNEL_OP_EXPERT_H

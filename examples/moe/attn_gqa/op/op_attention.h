//
// Created by x00464572 on 2025/10/23.
//

#ifndef MEGAKERNEL_OP_ATTENTION_H
#define MEGAKERNEL_OP_ATTENTION_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
class OpRunnerAttention : public OpRunner {
    Result Build(OpGraphTileConverter &Converter, ModelArgs &OpArgs) override;
}
}


#endif //MEGAKERNEL_OP_ATTENTION_H

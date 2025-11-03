//
// Created by j50054405 on 2025/10/29.
//

#ifndef MEGAKERNEL_OP_GROUP_MATMUL_H
#define MEGAKERNEL_OP_GROUP_MATMUL_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
struct OpGroupMatmulArgs {
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t mask;
    OpGroupMatmulArgs(int32_t m_, int32_t n_, int32_t k_, int32_t mask_) : m(m_), n(n_), k(k_), mask(mask_) {}
};
class OpRunnerGroupMatmul : public OpRunner {
public:
    OpRunnerGroupMatmul(OpsInputAddr &OpInput_, OpGroupMatmulArgs &opArgs)
        : OpRunner(OpInput_),
          m(opArgs.m),
          n(opArgs.n),
          k(opArgs.k),
          mask(opArgs.mask)
    {
    }
    Result Build(OpGraphTileConverter &Converter) override;

    Result GenerateOutput() override;

private:
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t mask;
};
}
#endif  //MEGAKERNEL_OP_GROUP_MATMUL_H

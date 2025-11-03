//
// Created by x00464572 on 2025/10/27.
//

#ifndef MEGAKERNEL_OP_MATMUL_H
#define MEGAKERNEL_OP_MATMUL_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
struct OpMatmulArgs {
    int32_t m;
    int32_t n;
    int32_t k;
    OpMatmulArgs(int32_t m_, int32_t n_, int32_t k_) : m(m_), n(n_), k(k_) {}
};
class OpRunnerMatmul : public OpRunner {
public:
    OpRunnerMatmul(OpsInputAddr &OpInput_, OpMatmulArgs &opArgs)
        : OpRunner(OpInput_),
          m(opArgs.m),
          n(opArgs.n),
          k(opArgs.k)
    {
    }
    Result Build(OpGraphTileConverter &Converter) override;

    Result GenerateOutput() override;

private:
    int32_t m;
    int32_t n;
    int32_t k;
};
}
#endif  //MEGAKERNEL_OP_MATMUL_H

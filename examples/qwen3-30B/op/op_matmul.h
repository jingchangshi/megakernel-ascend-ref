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

struct MatmulArgs {
    void *hidden_states_;
    void *weight_;
    void *output_;
    uint64_t M_, N_, K_;
    uint64_t projTM_, projTN_;

    MatmulArgs(void *hidden_states, void *weight, void *output, uint64_t M, uint64_t N, uint64_t K, uint64_t projTM,
               uint64_t projTN)
        : hidden_states_(hidden_states),
          weight_(weight),
          output_(output),
          M_(M),
          N_(N),
          K_(K),
          projTM_(projTM),
          projTN_(projTN)
    {
    }
};
template <typename DataType>
class OpRunnerMatmul : public OpRunner {
public:
    OpRunnerMatmul(OpsInputAddr &OpInput, DataType *weight, OpMatmulArgs &opArgs)
        : OpRunner(OpInput),
          weight_(weight),
          m(opArgs.m),
          n(opArgs.n),
          k(opArgs.k)
    {
        OpInput_.push_back(weight);
    }
    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    Result GenerateOutput() override;

private:
    int32_t m;
    int32_t n;
    int32_t k;
    DataType *weight_;
};
}
#endif  //MEGAKERNEL_OP_MATMUL_H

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

// prepare args for op and pass to opHandle
struct GroupedMatmulArgs {
    void *A, *B, *C;
    uint64_t M, N, K;
    void *groupList;
    uint64_t TN;

    GroupedMatmulArgs(void *A_, void *B_, void *C_, uint64_t M_, uint64_t N_, uint64_t K_, void *groupList_, uint64_t TN_)
        : A(A_),
          B(B_),
          C(C_),
          M(M_),
          N(N_),
          K(K_),
          groupList(groupList_),
          TN(TN_){}
};
    template <typename DataType>
class OpRunnerGroupMatmul : public OpRunner {
public:
    OpRunnerGroupMatmul(OpsInputAddr &OpInput, DataType* weight, OpGroupMatmulArgs &opArgs)
        : OpRunner(OpInput),
        weight_(weight),
          m(opArgs.m),
          n(opArgs.n),
          k(opArgs.k),
          mask(opArgs.mask)
    {
        OpInput_.push_back(weight);
    }
    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    Result GenerateOutput() override;

private:
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t mask;
    DataType* weight_;
};
}
#endif  //MEGAKERNEL_OP_GROUP_MATMUL_H

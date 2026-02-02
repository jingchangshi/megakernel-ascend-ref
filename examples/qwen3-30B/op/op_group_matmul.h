//
// Created by j50054405 on 2025/10/29.
//

#ifndef MEGAKERNEL_OP_GROUP_MATMUL_H
#define MEGAKERNEL_OP_GROUP_MATMUL_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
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
    GroupedMatmulArgs(uint64_t M_, uint64_t N_, uint64_t K_, uint64_t TN_)
        : M(M_),
          N(N_),
          K(K_),
          TN(TN_){}
};

template <typename DataType>
class OpRunnerGroupMatmul : public OpRunner {
public:
    OpRunnerGroupMatmul(std::string &name, OpsInputAddr &OpInput, DataType* weight, GroupedMatmulArgs &opArgs, int32_t mask, std::string kernelPath, const std::string &kernelName, LayerWorkSpace *workSpace, ModelArgs &opArgs1, bool flag = true)
        : OpRunner(name,opArgs1),
        weight_(weight),
          m_(opArgs.M),
          n_(opArgs.N),
          k_(opArgs.K),
          tn_(opArgs.TN),
          kernelPath_(kernelPath),
          kernelName_(kernelName),
          flag_(flag),
    mask_(mask)
    {
        OpInput_ = OpInput;
        OpInput_.push_back(weight);
        LayerWorkSpace_ = workSpace;
    }
    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    Result GenerateOutput() override;

    Result Check() override;

private:
    int32_t m_;
    int32_t n_;
    int32_t k_;
    int32_t tn_;
    int32_t mask_;
    DataType* weight_;
    std::string kernelPath_;
    std::string kernelName_;
    bool flag_;
    void *A_, *B_;
};
}
#endif  //MEGAKERNEL_OP_GROUP_MATMUL_H

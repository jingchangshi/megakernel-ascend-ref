//
// Created by x00464572 on 2025/10/27.
//

#ifndef MEGAKERNEL_OP_MATMUL_H
#define MEGAKERNEL_OP_MATMUL_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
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
    MatmulArgs(uint64_t M, uint64_t N, uint64_t K, uint64_t projTM,
               uint64_t projTN)
        : M_(M),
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
    OpRunnerMatmul(std::string &name,
                   DataType *OpInput,
                   DataType *weight,
                   LayerWorkSpace *workSpace,
                   MatmulArgs &opArgs,
                   std::string &kernelPath,
                   const std::string &kernelName,
                   bool isShmem = false,
                   bool isTile = false)
        : OpRunner(name),
          weight_(weight),
          m(opArgs.M_),
          n(opArgs.N_),
          k(opArgs.K_),
          tm(opArgs.projTM_),
          tn(opArgs.projTN_),
          kernelPath_(kernelPath),
          kernelName_(kernelName),
          allocShmem(isShmem),
          isTileGraph(isTile)
    {
        OpInput_.push_back(OpInput);
        OpInput_.push_back(weight);
        LayerWorkSpace_ = workSpace;
    }
    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    Result GenerateOutput() override;

    Result Check() override;

private:
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t tm;
    int32_t tn;
    DataType *weight_;
    bool allocShmem = false;
    bool isTileGraph = false;
    std::string kernelPath_;
    std::string kernelName_;
};

    template<typename DataType>
    Result OpRunnerMatmul<DataType>::Check()
    {
        return 0;
    }
}
#endif  //MEGAKERNEL_OP_MATMUL_H

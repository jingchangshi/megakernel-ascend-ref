//
// Created by j50054405 on 2025/10/29.
//

#ifndef MEGAKERNEL_OP_FAI_H
#define MEGAKERNEL_OP_FAI_H
#include "common.h"
#include "op_runner.h"
#include "fai_tiling.h"

namespace Mega {
class OpRunnerFAI : public OpRunner {
public:
    OpRunnerFAI(std::string &name, OpsInputAddr &OpInput, LayerWorkSpace *workSpace, ModelArgs &opArgs, uint64_t max_seq_len) : OpRunner(name), OpArgs(opArgs), max_seq_len_(max_seq_len){
        OpInput_ = OpInput;
        LayerWorkSpace_ = workSpace;
        maskType = opArgs.MaskType;
        numBlocks = opArgs.KVNumBlocks;
        tilingData_ = nullptr;
    }

    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    Result GenerateOutput() override;

    Result Check() override;

private:
    ModelArgs OpArgs;
    int32_t kvSeqlen = 1200;
    int32_t qSeqlen = 1;
    int32_t blockSize = 128;
    int32_t maskType = 1;
    int32_t numBlocks = 128;
    uint64_t max_seq_len_;
    void *tilingData_;
};
}
#endif  //MEGAKERNEL_OP_FAI_H

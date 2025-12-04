//
// Created by x00464572 on 2025/11/20.
//

#ifndef MEGAKERNEL_OP_REDUCE_SCATTER_H
#define MEGAKERNEL_OP_REDUCE_SCATTER_H
#include <map>
#include "common.h"
#include "op_runner.h"
namespace Mega {
    template <typename DataType>
    class OpReduceScatter : public OpRunner {
        public:
        OpReduceScatter(std::string &name, DataType *inData, uint32_t trans_size, LayerWorkSpace *workSpace, ModelArgs &opArgs)
        : OpRunner(name),
        trans_size_(trans_size),
        rank_id(opArgs.rankId),
        n_ranks(opArgs.ranks),
            OpArgs(opArgs)
        {
            OpInput_.push_back(inData);
            LayerWorkSpace_ = workSpace;
        }

        Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

        Result GenerateOutput() override;

        Result Check() override;

        private:
        ModelArgs OpArgs;
        uint32_t rank_id;
        uint32_t n_ranks;
//        uint64_t local_mem_size = 1024UL * 1024UL * 1024UL;
//        uint32_t g_npus;
//        uint32_t f_npu;
        std::string ipport = "tcp://127.0.0.1:8766";
        uint32_t trans_size_ = 2048;

    };
}
#endif //MEGAKERNEL_OP_REDUCE_SCATTER_H

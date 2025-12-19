//
// Created by x00464572 on 2025/11/20.
//

#ifndef MEGAKERNEL_OP_ALLREDUCE_H
#define MEGAKERNEL_OP_ALLREDUCE_H
#include <map>
#include "common.h"
#include "op_runner.h"
namespace Mega {
    template <typename DataType>
    class OpAllReduce : public OpRunner {
        public:
        OpAllReduce(std::string &name, DataType *inData, uint32_t trans_size, LayerWorkSpace *workSpace, ModelArgs &opArgs)
        : OpRunner(name),
        trans_size_(trans_size),
        rank_id(opArgs.rankId),
        n_ranks(opArgs.ranks),
            OpArgs(opArgs)
        {
            OpInput_.push_back(inData);
            LayerWorkSpace_ = workSpace;
            tilingData_ = nullptr;
        }

        Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

        Result GenerateOutput() override;

        Result Check() override;

        private:
        ModelArgs OpArgs;
        uint32_t rank_id;
        uint32_t n_ranks;
        std::string ipport = "tcp://127.0.0.1:8766";
        uint32_t trans_size_;
        void *tilingData_;
    };
}
#endif //MEGAKERNEL_OP_ALLREDUCE_H

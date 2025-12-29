#ifndef MEGAKERNEL_OP_GATHER_V2_H
#define MEGAKERNEL_OP_GATHER_V2_H
#include "common.h"
#include "op_runner.h"
#include "data_type.h"

namespace Mega {
    template <typename DataType>
    class OpRunnerGatherV2 : public OpRunner {
    public:
        OpRunnerGatherV2(std::string &name, DataType *vocab_weight, DataType *inputIds, ModelArgs& opArgs) :
        OpRunner(name),
        OpArgs(opArgs) 
        {   
            OpInput_.push_back(vocab_weight);
            OpInput_.push_back(inputIds);
        }
        std::map<std::string, std::shared_ptr<OpRunner>> &GetOpOutputs()
        {
            return OpRunners_;
        }

        Result Build(OpGraphTileConverter &Converter, uint32_t layerId)  override;;

        Result GenerateOutput() override;

        Result Check();

    private:
        ModelArgs OpArgs;
        int64_t indicesSize_;
        int64_t vocabSize_;
        int64_t hiddenSize_;
        int64_t batchSize_;
        int64_t seqLen_;
        void *tokens_;
        void *hiddenOut_;
        void *axis_;
        void *workspace_;
        std::map<std::string, std::shared_ptr<OpRunner>> OpRunners_;
    };
}
#endif  // MEGAKERNEL_OP_GATHER_V2_H

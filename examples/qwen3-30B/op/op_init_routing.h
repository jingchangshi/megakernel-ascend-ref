//
// Created by j50054405 on 2025/10/29.
//

#ifndef MEGAKERNEL_OP_INIT_ROUTING_H
#define MEGAKERNEL_OP_INIT_ROUTING_H
#include "common.h"
#include "op_runner.h"
namespace Mega {
//template <typename DataType>
class OpRunnerInitRouting : public OpRunner {
public:
    OpRunnerInitRouting(std::string &name, OpsInputAddr &OpInput, LayerWorkSpace *workSpace, ModelArgs &opArgs) 
    : OpRunner(name, opArgs){
        LayerWorkSpace_ = workSpace;
        OpInput_ = OpInput;
        tilingData_ = nullptr;
    }

    Result Build(OpGraphTileConverter &Converter, uint32_t layerId) override;

    Result GenerateOutput() override;

    Result Check() override;

private:
    bool prepare_data(std::vector<uint8_t> &tilingHost, void *xDevice_, void *rowIdxDevice_,
                                           void *expertIdxDevice_);
    size_t expandedX_FileSize;
    size_t expandedRowIdx_FileSize;
    size_t expandedExpertIdx_FileSize;
    size_t workspace_FileSize;
    void *tilingData_;
};
}
#endif  //MEGAKERNEL_OP_INIT_ROUTING_H

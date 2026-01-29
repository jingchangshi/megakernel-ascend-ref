#include "op_gather_v2.h"
#include <experiment/runtime/runtime/kernel.h>
#include <experiment/runtime/runtime/rt_ffts.h>
#include <unistd.h>
#include <vector>
#include <acl/acl.h>
#include <iostream>
#include <cstring>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <cstdint>

#include "megakernel.h"
#include "data_pack.h"

#include "tiling/platform/platform_ascendc.h"

#include "helper_funcs.hpp"
#include "prof_utils.h"
#include "data_type.h"
#include "common_type.hpp"
#include "helper_func.hpp"
#include "../../embedding/tiling/tiling_data.h"


const static int64_t BUFFER_NUM = 2;
const static int64_t INDICES_SIZE = 8192;

namespace Mega {

template<typename DataType>
Result OpRunnerGatherV2<DataType>::Build(OpGraphTileConverter& Converter, uint32_t layerId)
{   
    // ----- workspace
    GenerateOutput();

    // ----- 模型参数
    batchSize_ = OpArgs.batch_size;
    seqLen_ = OpArgs.seq_len;
    indicesSize_ = batchSize_ * seqLen_; // 1
    vocabSize_ = OpArgs.vocab_size; //129280;
    hiddenSize_ = OpArgs.hidden_size;
    // const uint32_t dataType = TENSOR_DTYPE_BF16; //TENSOR_DTYPE_FLOAT16
    int64_t outerSize = 1;
    uint32_t totalCore = indicesSize_;

    // TODO   uint32_t ubSize = PlatformInfo::Instance().GetUbSize();  // A2: 192K
    uint32_t ubSize = 192 * 1024;
    int64_t gatherSize = indicesSize_ / batchSize_; // 1/ 1 = 1
    int64_t blockFactor = batchSize_ * outerSize * gatherSize / totalCore; // 1 * 1 * 1 /1 = 1
    int64_t tailBlockFactor = batchSize_ * outerSize * gatherSize - blockFactor * totalCore; // 1 * 1 * 32 - 1 * 32 = 0
    int64_t ySize = batchSize_ * outerSize * gatherSize * hiddenSize_; // 1 * 1 * 32 * 512 = 16384

    int64_t ubBlockSize = 32; //32;
    int64_t improveDtypeSize = sizeof(DataType); // 4;
    int64_t ubAviable = (ubSize - INDICES_SIZE) / ubBlockSize * ubBlockSize / improveDtypeSize / BUFFER_NUM;
    int64_t needCoreNum = tailBlockFactor;
    
    // output ptr
    void* axis;

    // Tiling data
    auto *argsPtr = (TileOps::GatherV2TilingData *)malloc(sizeof(TileOps::GatherV2TilingData));
    argsPtr->inData = (bfloat16 *)OpInput_[0];  // 权重，走加载
    argsPtr->indices = (bfloat16 *)OpInput_[1]; // tokens
    argsPtr->outData = (bfloat16 *)OpOutput_[0];
    argsPtr->axis = axis;
    argsPtr->needCoreNum = needCoreNum;
    argsPtr->batchSize = batchSize_;
    argsPtr->outerSize = outerSize;
    argsPtr->gatherDimSize = vocabSize_;
    argsPtr->gatherSize = gatherSize;
    argsPtr->innerSize = hiddenSize_;
    argsPtr->xSize = 0;
    argsPtr->indicesSize = indicesSize_;
    argsPtr->ySize = ySize;
    argsPtr->negativeIndexSupport = false;
    argsPtr->perCoreElements = blockFactor;
    argsPtr->lastCoreElements = tailBlockFactor;
    argsPtr->maxElement = ubAviable; // 23Kb
    argsPtr->indiceUbSize = INDICES_SIZE;
    argsPtr->dtypeSize = improveDtypeSize; // 4;
    argsPtr->supportOutOfBoundIndex = 0;
    std::string op_path = "embed";
    auto gatherNode = std::make_shared<OpNode>(
                                            OpOutput_,
                                            OpInput_,
                                            std::vector<std::vector<int>>{std::vector<int>{int(indicesSize_), int(hiddenSize_)}},
                                            totalCore,
                                            "gather_v2",
                                            OpArgs.OpPath[op_path].c_str(),
                                            argsPtr,
                                            sizeof(TileOps::GatherV2TilingData), 
                                            1);

    Converter.addOp(gatherNode);

    return MEGA_OK;
}

template<typename DataType>
Result OpRunnerGatherV2<DataType>::GenerateOutput()
{
    void *output_ptr;
    size_t output_size = OpArgs.batch_size * OpArgs.seq_len * OpArgs.hidden_size * sizeof(DataType);
    
    CHECK_ACL(aclrtMalloc(&output_ptr, output_size, ACL_MEM_MALLOC_HUGE_FIRST));
    OpOutput_.push_back(output_ptr);

    return MEGA_OK;
}
template<typename DataType>
Result OpRunnerGatherV2<DataType>::Check()
{
    std::string dataPath;
    GetCheckResultPath(dataPath, true, OpArgs.ranks,OpArgs.rankId, OpArgs.layerCount);
    p_debug("Data path of op %s for check: %s\n", GetName().c_str(), dataPath.c_str());

    try{
        DUMP_INPUT(input, GetName(), 1, OpArgs.batch_size * OpArgs.seq_len * sizeof(int64_t));
        DUMP(output, GetName(), 0, OpArgs.batch_size * OpArgs.seq_len * OpArgs.hidden_size * sizeof(DataType));
    } catch (const std::exception& e) {
        std::cerr << "写入失败：" << e.what() << std::endl;
        return 1;
    }

    return 0;
}
template class OpRunnerGatherV2<bfloat16>;  // 实例化整个类
}
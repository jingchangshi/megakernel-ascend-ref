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
        batchSize_ = OpArgs.num_token;
        seqLen_ = OpArgs.seq_len;
        indicesSize_ = batchSize_ * seqLen_; // 1
        vocabSize_ = OpArgs.vocab_size; //129280;
        hiddenSize_ = OpArgs.hidden_size;
        // const uint32_t dataType = TENSOR_DTYPE_BF16; //TENSOR_DTYPE_FLOAT16
        int64_t outerSize = 1;
        uint32_t totalCore = 16;
        std::cout << "OpRunnerGatherV2 batchSize_: "<< batchSize_ << " seqLen_: "<< seqLen_ << " hiddenSize_: "<<  hiddenSize_ << " sizeof(DataType): " << sizeof(DataType) << std::endl;

        // TODO   uint32_t ubSize = PlatformInfo::Instance().GetUbSize();  // A2: 192K
        uint32_t ubSize = 192 * 1024;
        int64_t gatherSize = indicesSize_ / batchSize_; // 1/ 1 = 1
        int64_t blockFactor = batchSize_ * outerSize * gatherSize / totalCore; // 1 * 1 * 1 /1 = 1
        int64_t tailBlockFactor = batchSize_ * outerSize * gatherSize - blockFactor * totalCore; // 1 * 1 * 32 - 1 * 32 = 0
        int64_t ySize = batchSize_ * outerSize * gatherSize * hiddenSize_; // 1 * 1 * 32 * 512 = 16384
        std::cout << " blockFactor " << blockFactor << " tailBlockFactor "  << tailBlockFactor <<std::endl;

//        int64_t ubBlockSize = 32 / sizeof(DataType); //32;
        int64_t ubBlockSize = 32; //32;
        int64_t improveDtypeSize = sizeof(DataType); // 4;
        std::cout << "OpRunnerGatherV2 ubBlockSize " << ubBlockSize << " OpRunnerGatherV2 improveDtypeSize " << improveDtypeSize <<std::endl;
        int64_t ubAviable = (ubSize - INDICES_SIZE) / ubBlockSize * ubBlockSize / improveDtypeSize / BUFFER_NUM;
        std::cout << "OpRunnerGatherV2 (ubSize - INDICES_SIZE) / ubBlockSize " << (ubSize - INDICES_SIZE) / ubBlockSize <<std::endl;
        std::cout << "OpRunnerGatherV2 (ubSize - INDICES_SIZE) / ubBlockSize " << (ubSize - INDICES_SIZE) / ubBlockSize * ubBlockSize / improveDtypeSize <<std::endl;
        std::cout << "OpRunnerGatherV2 ubAviable " << ubAviable <<std::endl;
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
        std::cout << "OpRunnerGatherV2 OpOutput_ " << OpOutput_[0] <<std::endl;
        std::cout << "OpRunnerGatherV2 OpInput_0 " << OpInput_[0] <<std::endl;
        std::cout << "OpRunnerGatherV2 OpInput_1 " << OpInput_[1] <<std::endl;

        std::cout << "OpRunnerGatherV2 argsPtr->inData " << argsPtr->inData <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->indices " << argsPtr->indices <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->outData " << argsPtr->outData <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->axis " << argsPtr->axis <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->workspace " << argsPtr->workspace <<std::endl;

        std::cout << "OpRunnerGatherV2 argsPtr->needCoreNum " << argsPtr->needCoreNum <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->batchSize " << argsPtr->batchSize <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->outerSize " << argsPtr->outerSize <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->gatherDimSize " << argsPtr->gatherDimSize <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->gatherSize " << argsPtr->gatherSize <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->innerSize " << argsPtr->innerSize <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->indicesSize " << argsPtr->indicesSize <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->perCoreElements " << argsPtr->perCoreElements <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->lastCoreElements " << argsPtr->lastCoreElements <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->ySize " << argsPtr->ySize <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->maxElement " << argsPtr->maxElement <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->indiceUbSize " << argsPtr->indiceUbSize <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->dtypeSize " << argsPtr->dtypeSize <<std::endl;
        std::cout << "OpRunnerGatherV2 argsPtr->supportOutOfBoundIndex " << argsPtr->supportOutOfBoundIndex <<std::endl;

        std::cout << "----------sizeof(TileOps::GatherV2TilingData)---- " << sizeof(TileOps::GatherV2TilingData) << std::endl;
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
       
        std::cout << "OpRunnerGatherV2 GenerateOutput" << std::endl;
        
        // TODO 参考allreduce。这里也*2
        void *output_ptr;
        size_t output_size = OpArgs.num_token * OpArgs.hidden_size * sizeof(DataType);
        
        CHECK_ACL(aclrtMalloc(&output_ptr, output_size, ACL_MEM_MALLOC_HUGE_FIRST));
        std::cout <<"out put size: "<< output_size << "output_ptr: " << output_ptr << std::endl;
        OpOutput_.push_back(output_ptr);
           
        
        return MEGA_OK;
    }
    template<typename DataType>
    Result OpRunnerGatherV2<DataType>::Check()
    {
        // for (int64_t i = 0; i < indicesSize_; ++i) {
        //     int64_t token = hostTokens[i];
        //     int64_t outputOffset = i * hiddenSize_;
        //     int64_t weightOffset = token * hiddenSize_;
        //     for (int64_t j = 0; j < hiddenSize_; ++j) {
        //         if (hostHiddenOut[outputOffset + j] != static_cast<float>(hostVocabWeight[weightOffset + j])) {
        //             std::cout << "错误：GatherV2 操作结果不正确" << std::endl;
        //             return 1;
        //         }
        //     }
        // }
        return 0;
    }
    template class OpRunnerGatherV2<bfloat16>;  // 实例化整个类
}